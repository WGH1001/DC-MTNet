# -*- coding: utf-8 -*-
"""Top-level DC-MTNet multi-task wrapper supporting configurable STL / 2-task / 3-task modes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from models.adapters.foda import DEFAULT_STRIP_KERNELS, MultiTaskAdapterBank
from models.backbones.base import BaseBackbone
from models.backbones.registry import build_backbone
from models.heads.cls_head import ClsHead
from models.heads.fcos_head import FCOSLiteHead
from models.heads.seg_head import SegFPNHead

VALID_TASKS = ("cls", "seg", "det")


class DCMTNet(nn.Module):
    """Decoupled and Conflict-Aware Multi-Task Network (DC-MTNet)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        tasks: Sequence[str] = ("cls", "seg", "det"),
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        has_mask: bool = True,
        adapter_type: str = "foda",
        adapter_rank: int = 32,
        strip_kernels: Sequence[int] = DEFAULT_STRIP_KERNELS,
        use_haar: bool = True,
        use_strip: bool = True,
        use_gcti: bool = True,
        orth_weight: float = 0.05,
        adapter_init_scale: float = 0.05,
        cls_hidden_dim: int = 256,
        cls_dropout: float = 0.2,
        seg_fpn_dim: int = 128,
        det_fpn_dim: int = 128,
        use_mask_guided_assign: bool = False,
    ) -> None:
        super().__init__()
        clean_tasks = [t.strip().lower() for t in tasks]
        if not clean_tasks or any(t not in VALID_TASKS for t in clean_tasks):
            raise ValueError(f"tasks must be a non-empty subset of {VALID_TASKS}, got {tasks}")
        if "seg" in clean_tasks and (not has_mask or num_seg_classes <= 0):
            raise ValueError("Task 'seg' cannot be enabled when has_mask=False or num_seg_classes<=0.")

        self.tasks: List[str] = clean_tasks
        self.has_mask: bool = bool(has_mask)
        # Fairness & safety guard: automatically disable mask-guided assignment when dataset has no masks
        self.effective_mask_guided_assign: bool = bool(use_mask_guided_assign) and self.has_mask

        self.backbone: BaseBackbone = build_backbone(backbone_name, pretrained=pretrained)
        channels = self.backbone.out_channels

        self.adapter_bank = MultiTaskAdapterBank(
            in_channels=channels,
            tasks=self.tasks,
            adapter_type=adapter_type,
            rank=adapter_rank,
            strip_kernels=strip_kernels,
            use_haar=use_haar,
            use_strip=use_strip,
            use_gcti=use_gcti,
            orth_weight=orth_weight,
            init_scale=adapter_init_scale,
        )

        self.heads = nn.ModuleDict()
        if "cls" in self.tasks:
            self.heads["cls"] = ClsHead(
                in_channels_s3=channels[2],
                in_channels_s4=channels[3],
                num_classes=num_cls_classes,
                hidden_dim=cls_hidden_dim,
                dropout=cls_dropout,
            )
        if "seg" in self.tasks:
            self.heads["seg"] = SegFPNHead(
                in_channels=channels,
                num_classes=num_seg_classes,
                fpn_dim=seg_fpn_dim,
            )
        if "det" in self.tasks:
            self.heads["det"] = FCOSLiteHead(
                in_channels=channels,
                num_classes=num_det_classes,
                fpn_dim=det_fpn_dim,
                strides=self.backbone.strides,
                use_mask_guided_assign=self.effective_mask_guided_assign,
            )

    def get_backbone_stage_params(self, trainable_only: bool = True) -> Dict[str, List[nn.Parameter]]:
        """Expose verified 4-stage shared backbone parameter groups for LCGR."""
        return self.backbone.get_stage_param_groups(trainable_only=trainable_only)

    def get_task_specific_params(self, task: str) -> List[nn.Parameter]:
        """Collect all task-specific parameters (adapter + GCTI destination + task head)."""
        if task not in self.tasks:
            raise ValueError(f"Task '{task}' is not active in {self.tasks}")
        params = list(self.adapter_bank.get_task_params(task))
        params.extend(p for p in self.heads[task].parameters() if p.requires_grad)
        return params

    def get_adapter_param_stats(self) -> Dict[str, Any]:
        """Report exact backbone vs adapter vs head parameter counts and overhead ratios."""
        backbone_n = sum(p.numel() for p in self.backbone.parameters())
        adapter_n = sum(p.numel() for p in self.adapter_bank.parameters())
        head_n = sum(p.numel() for p in self.heads.parameters())
        total_n = sum(p.numel() for p in self.parameters())
        per_task_adapter = {
            t: sum(p.numel() for p in self.adapter_bank.get_task_params(t)) for t in self.tasks
        }
        return {
            "backbone_params": backbone_n,
            "adapter_params": adapter_n,
            "adapter_ratio_pct": (100.0 * adapter_n / backbone_n) if backbone_n > 0 else 0.0,
            "per_task_adapter_params": per_task_adapter,
            "per_task_adapter_ratio_pct": {
                t: (100.0 * n / backbone_n) if backbone_n > 0 else 0.0
                for t, n in per_task_adapter.items()
            },
            "head_params": head_n,
            "total_params": total_n,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        target_hw = (int(x.shape[2]), int(x.shape[3]))
        shared_feats = self.backbone(x)
        task_feats, l_orth, diag = self.adapter_bank(shared_feats, return_diagnostics=return_diagnostics)

        outputs: Dict[str, Any] = {"l_orth": l_orth}
        if "cls" in self.tasks:
            outputs["cls"] = self.heads["cls"](task_feats["cls"])
        if "seg" in self.tasks:
            outputs["seg"] = self.heads["seg"](task_feats["seg"], target_hw=target_hw)
        if "det" in self.tasks:
            outputs["det"] = self.heads["det"](task_feats["det"])
        if return_diagnostics:
            outputs["diagnostics"] = diag
        return outputs


def build_model(cfg: Dict[str, Any]) -> DCMTNet:
    """Instantiate DCMTNet directly from a resolved YAML configuration dictionary."""
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    adapter_cfg = model_cfg.get("adapter", {})
    heads_cfg = model_cfg.get("heads", {})
    cls_cfg = heads_cfg.get("cls", {})
    seg_cfg = heads_cfg.get("seg", {})
    det_cfg = heads_cfg.get("det", {})

    has_mask = bool(data_cfg.get("has_mask", True))
    default_tasks = ["cls", "seg", "det"] if has_mask else ["cls", "det"]
    tasks = model_cfg.get("tasks", default_tasks)

    return DCMTNet(
        backbone_name=model_cfg.get("backbone", "convnext_tiny"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        tasks=tasks,
        num_cls_classes=int(data_cfg.get("num_cls_classes", 3)),
        num_seg_classes=int(data_cfg.get("num_seg_classes", 4 if has_mask else 0)),
        num_det_classes=int(data_cfg.get("num_det_classes", 3)),
        has_mask=has_mask,
        adapter_type=adapter_cfg.get("type", "foda"),
        adapter_rank=int(adapter_cfg.get("rank", 32)),
        strip_kernels=adapter_cfg.get("strip_kernels", DEFAULT_STRIP_KERNELS),
        use_haar=bool(adapter_cfg.get("use_haar", True)),
        use_strip=bool(adapter_cfg.get("use_strip", True)),
        use_gcti=bool(adapter_cfg.get("use_gcti", True)),
        orth_weight=float(adapter_cfg.get("orth_weight", 0.05)),
        adapter_init_scale=float(adapter_cfg.get("init_scale", 0.05)),
        cls_hidden_dim=int(cls_cfg.get("hidden_dim", 256)),
        cls_dropout=float(cls_cfg.get("dropout", 0.2)),
        seg_fpn_dim=int(seg_cfg.get("fpn_dim", 128)),
        det_fpn_dim=int(det_cfg.get("fpn_dim", 128)),
        use_mask_guided_assign=bool(det_cfg.get("use_mask_guided_assign", False)),
    )
