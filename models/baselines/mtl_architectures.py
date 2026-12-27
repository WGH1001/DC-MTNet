# -*- coding: utf-8 -*-
"""Survey-aligned MTL architecture baselines sharing identical Cls/Seg/FCOS-lite heads for fair E1 comparison.

Implements:
- MTANNet (Liu et al., CVPR 2019): Multi-Task Attention Network with per-stage soft masks
- CrossStitchNet (Misra et al., CVPR 2016): Parallel per-task backbones coupled via 4-stage Cross-Stitch units
- PolyhistorAdapterNet (Liu et al., NeurIPS 2022): Factorized hypernetwork low-rank MTL adapters
- build_mtl_model(cfg): Unified factory dispatching dc_mtnet / hard_sharing / residual_adapters / mtan / cross_stitch / polyhistor
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.adapters.foda import compute_stage_rank, make_group_norm
from models.backbones.base import STAGE_NAMES
from models.backbones.registry import build_backbone
from models.heads.cls_head import ClsHead
from models.heads.fcos_head import FCOSLiteHead
from models.heads.seg_head import SegFPNHead
from models.mtl_net import DCMTNet, VALID_TASKS, build_model


def _build_shared_heads(
    channels: Sequence[int],
    strides: Sequence[int],
    tasks: Sequence[str],
    num_cls_classes: int,
    num_seg_classes: int,
    num_det_classes: int,
    cls_hidden_dim: int = 256,
    cls_dropout: float = 0.2,
    seg_fpn_dim: int = 128,
    det_fpn_dim: int = 128,
    use_mask_guided_assign: bool = False,
) -> nn.ModuleDict:
    heads = nn.ModuleDict()
    if "cls" in tasks:
        heads["cls"] = ClsHead(
            in_channels_s3=int(channels[2]),
            in_channels_s4=int(channels[3]),
            num_classes=num_cls_classes,
            hidden_dim=cls_hidden_dim,
            dropout=cls_dropout,
        )
    if "seg" in tasks:
        heads["seg"] = SegFPNHead(
            in_channels=channels,
            num_classes=num_seg_classes,
            fpn_dim=seg_fpn_dim,
        )
    if "det" in tasks:
        heads["det"] = FCOSLiteHead(
            in_channels=channels,
            num_classes=num_det_classes,
            fpn_dim=det_fpn_dim,
            strides=strides,
            use_mask_guided_assign=use_mask_guided_assign,
        )
    return heads


def _validate_tasks(tasks: Sequence[str], has_mask: bool, num_seg_classes: int) -> List[str]:
    clean = [t.strip().lower() for t in tasks]
    if not clean or any(t not in VALID_TASKS for t in clean):
        raise ValueError(f"tasks must be a non-empty subset of {VALID_TASKS}, got {tasks}")
    if "seg" in clean and (not has_mask or num_seg_classes <= 0):
        raise ValueError("Task 'seg' cannot be enabled when has_mask=False or num_seg_classes<=0.")
    return clean


class _MTANTaskBranch(nn.Module):
    """Task-specific 4-stage soft attention branch for MTAN."""

    def __init__(self, in_channels: Sequence[int], attn_dim: int = 64) -> None:
        super().__init__()
        self.mask_gens = nn.ModuleList()
        self.down_links = nn.ModuleList()
        for idx, c_s in enumerate(in_channels):
            in_c = int(c_s) if idx == 0 else int(c_s) + int(in_channels[idx - 1])
            mid = min(int(c_s), max(attn_dim, int(c_s) // 4))
            self.mask_gens.append(
                nn.Sequential(
                    nn.Conv2d(in_c, mid, kernel_size=1, bias=False),
                    make_group_norm(mid),
                    nn.GELU(),
                    nn.Conv2d(mid, int(c_s), kernel_size=1, bias=True),
                    nn.Sigmoid(),
                )
            )
            if idx > 0:
                self.down_links.append(
                    nn.Sequential(
                        nn.Conv2d(
                            int(in_channels[idx - 1]),
                            int(in_channels[idx - 1]),
                            kernel_size=3,
                            stride=2,
                            padding=1,
                            groups=int(in_channels[idx - 1]),
                            bias=False,
                        ),
                        make_group_norm(int(in_channels[idx - 1])),
                        nn.GELU(),
                    )
                )

    def forward(self, shared_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        task_feats: List[torch.Tensor] = []
        prev: torch.Tensor | None = None
        for idx, f_s in enumerate(shared_feats):
            if idx == 0 or prev is None:
                mask = self.mask_gens[idx](f_s)
            else:
                prev_ds = self.down_links[idx - 1](prev)
                if prev_ds.shape[-2:] != f_s.shape[-2:]:
                    prev_ds = F.interpolate(prev_ds, size=f_s.shape[-2:], mode="bilinear", align_corners=False)
                mask = self.mask_gens[idx](torch.cat([f_s, prev_ds], dim=1))
            a_s = f_s * mask
            task_feats.append(a_s)
            prev = a_s
        return task_feats


class MTANNet(nn.Module):
    """Multi-Task Attention Network baseline (Liu et al., CVPR 2019)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        tasks: Sequence[str] = ("cls", "seg", "det"),
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        has_mask: bool = True,
        attn_dim: int = 64,
        cls_hidden_dim: int = 256,
        cls_dropout: float = 0.2,
        seg_fpn_dim: int = 128,
        det_fpn_dim: int = 128,
        use_mask_guided_assign: bool = False,
    ) -> None:
        super().__init__()
        self.tasks = _validate_tasks(tasks, has_mask, num_seg_classes)
        self.has_mask = bool(has_mask)
        self.effective_mask_guided_assign = bool(use_mask_guided_assign) and self.has_mask
        self.backbone = build_backbone(backbone_name, pretrained=pretrained)
        channels = self.backbone.out_channels

        self.task_attns = nn.ModuleDict(
            {t: _MTANTaskBranch(channels, attn_dim=attn_dim) for t in self.tasks}
        )
        self.heads = _build_shared_heads(
            channels=channels,
            strides=self.backbone.strides,
            tasks=self.tasks,
            num_cls_classes=num_cls_classes,
            num_seg_classes=num_seg_classes,
            num_det_classes=num_det_classes,
            cls_hidden_dim=cls_hidden_dim,
            cls_dropout=cls_dropout,
            seg_fpn_dim=seg_fpn_dim,
            det_fpn_dim=det_fpn_dim,
            use_mask_guided_assign=self.effective_mask_guided_assign,
        )

    def get_backbone_stage_params(self, trainable_only: bool = True) -> Dict[str, List[nn.Parameter]]:
        return self.backbone.get_stage_param_groups(trainable_only=trainable_only)

    def get_task_specific_params(self, task: str) -> List[nn.Parameter]:
        params = [p for p in self.task_attns[task].parameters() if p.requires_grad]
        params.extend(p for p in self.heads[task].parameters() if p.requires_grad)
        return params

    def get_adapter_param_stats(self) -> Dict[str, Any]:
        bb_n = sum(p.numel() for p in self.backbone.parameters())
        adp_n = sum(p.numel() for p in self.task_attns.parameters())
        head_n = sum(p.numel() for p in self.heads.parameters())
        return {
            "backbone_params": bb_n,
            "adapter_params": adp_n,
            "adapter_ratio_pct": (100.0 * adp_n / bb_n) if bb_n > 0 else 0.0,
            "head_params": head_n,
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Dict[str, Any]:
        target_hw = (int(x.shape[2]), int(x.shape[3]))
        shared_feats = self.backbone(x)
        task_feats = {t: self.task_attns[t](shared_feats) for t in self.tasks}

        outputs: Dict[str, Any] = {"l_orth": torch.zeros((), device=x.device, dtype=torch.float32)}
        if "cls" in self.tasks:
            outputs["cls"] = self.heads["cls"](task_feats["cls"])
        if "seg" in self.tasks:
            outputs["seg"] = self.heads["seg"](task_feats["seg"], target_hw=target_hw)
        if "det" in self.tasks:
            outputs["det"] = self.heads["det"](task_feats["det"])
        if return_diagnostics:
            det_feats = {t: [f.detach() for f in task_feats[t]] for t in self.tasks}
            outputs["diagnostics"] = {
                "task_output_feats": det_feats,
                "adapter_deltas": None,
                "decoupled_low_rank": det_feats,
                "haar_high_freq": None,
            }
        return outputs


class CrossStitchNet(nn.Module):
    """Cross-Stitch Networks baseline (Misra et al., CVPR 2016) with 4-stage linear feature mixing."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        tasks: Sequence[str] = ("cls", "seg", "det"),
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        has_mask: bool = True,
        cls_hidden_dim: int = 256,
        cls_dropout: float = 0.2,
        seg_fpn_dim: int = 128,
        det_fpn_dim: int = 128,
        use_mask_guided_assign: bool = False,
    ) -> None:
        super().__init__()
        self.tasks = _validate_tasks(tasks, has_mask, num_seg_classes)
        self.has_mask = bool(has_mask)
        self.effective_mask_guided_assign = bool(use_mask_guided_assign) and self.has_mask
        self.backbone_name = backbone_name.strip().lower()

        self.backbones = nn.ModuleDict(
            {t: build_backbone(backbone_name, pretrained=pretrained) for t in self.tasks}
        )
        # Keep alias to first backbone for channel/stride metadata compatibility
        ref_bb = self.backbones[self.tasks[0]]
        channels = ref_bb.out_channels
        strides = ref_bb.strides

        num_t = len(self.tasks)
        init_mat = torch.eye(num_t, dtype=torch.float32)
        if num_t > 1:
            init_mat = 0.9 * init_mat + (0.1 / float(num_t - 1)) * (1.0 - init_mat)
        self.stitch_alphas = nn.ParameterList(
            [nn.Parameter(init_mat.clone()) for _ in range(4)]
        )

        self.heads = _build_shared_heads(
            channels=channels,
            strides=strides,
            tasks=self.tasks,
            num_cls_classes=num_cls_classes,
            num_seg_classes=num_seg_classes,
            num_det_classes=num_det_classes,
            cls_hidden_dim=cls_hidden_dim,
            cls_dropout=cls_dropout,
            seg_fpn_dim=seg_fpn_dim,
            det_fpn_dim=det_fpn_dim,
            use_mask_guided_assign=self.effective_mask_guided_assign,
        )

    @property
    def backbone(self) -> nn.Module:
        """Expose first task backbone via property without duplicating module keys in state_dict()."""
        return self.backbones[self.tasks[0]]

    def get_backbone_stage_params(self, trainable_only: bool = True) -> Dict[str, List[nn.Parameter]]:
        groups: Dict[str, List[nn.Parameter]] = {st: [] for st in STAGE_NAMES}
        for t in self.tasks:
            sub = self.backbones[t].get_stage_param_groups(trainable_only=trainable_only)
            for st in STAGE_NAMES:
                groups[st].extend(sub[st])
        for s_idx, st in enumerate(STAGE_NAMES):
            alpha = self.stitch_alphas[s_idx]
            if not trainable_only or alpha.requires_grad:
                groups[st].append(alpha)
        return groups

    def get_task_specific_params(self, task: str) -> List[nn.Parameter]:
        return [p for p in self.heads[task].parameters() if p.requires_grad]

    def get_adapter_param_stats(self) -> Dict[str, Any]:
        bb_n = sum(p.numel() for p in self.backbones.parameters())
        adp_n = sum(p.numel() for p in self.stitch_alphas.parameters())
        head_n = sum(p.numel() for p in self.heads.parameters())
        return {
            "backbone_params": bb_n,
            "adapter_params": adp_n,
            "adapter_ratio_pct": (100.0 * adp_n / bb_n) if bb_n > 0 else 0.0,
            "head_params": head_n,
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Dict[str, Any]:
        target_hw = (int(x.shape[2]), int(x.shape[3]))
        is_swin = self.backbone_name == "swin_tiny"
        num_t = len(self.tasks)

        curr = {t: x for t in self.tasks}
        pyramids: Dict[str, List[torch.Tensor]] = {t: [] for t in self.tasks}

        for s_idx, st in enumerate(STAGE_NAMES):
            raw_stage = [getattr(self.backbones[t], st)(curr[t]) for t in self.tasks]
            alpha = self.stitch_alphas[s_idx].to(dtype=raw_stage[0].dtype)
            mixed: List[torch.Tensor] = []
            for i in range(num_t):
                m_i = alpha[i, 0] * raw_stage[0]
                for j in range(1, num_t):
                    m_i = m_i + alpha[i, j] * raw_stage[j]
                mixed.append(m_i)
            for i, t in enumerate(self.tasks):
                curr[t] = mixed[i]
                feat_out = mixed[i].permute(0, 3, 1, 2).contiguous() if is_swin else mixed[i]
                pyramids[t].append(feat_out)

        outputs: Dict[str, Any] = {"l_orth": torch.zeros((), device=x.device, dtype=torch.float32)}
        if "cls" in self.tasks:
            outputs["cls"] = self.heads["cls"](pyramids["cls"])
        if "seg" in self.tasks:
            outputs["seg"] = self.heads["seg"](pyramids["seg"], target_hw=target_hw)
        if "det" in self.tasks:
            outputs["det"] = self.heads["det"](pyramids["det"])
        if return_diagnostics:
            det_pyrs = {t: [f.detach() for f in pyramids[t]] for t in self.tasks}
            outputs["diagnostics"] = {
                "task_output_feats": det_pyrs,
                "adapter_deltas": None,
                "decoupled_low_rank": det_pyrs,
                "haar_high_freq": None,
            }
        return outputs


class _PolyhistorStageAdapter(nn.Module):
    """Factorized hypernetwork-generated low-rank adapter for one backbone stage."""

    def __init__(self, in_channels: int, rank: int, emb_dim: int = 16, init_scale: float = 0.01) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.rank = int(rank)
        # Shared down/up linear bases factorized across tasks
        self.shared_down = nn.Conv2d(self.in_channels, self.rank, kernel_size=1, bias=False)
        self.gn = make_group_norm(self.rank)
        self.shared_up = nn.Conv2d(self.rank, self.in_channels, kernel_size=1, bias=False)
        # Lightweight hypernetwork generating task-conditioned r x r core matrix + channel bias
        self.core_gen = nn.Sequential(
            nn.Linear(emb_dim, self.rank * 2),
            nn.GELU(),
            nn.Linear(self.rank * 2, self.rank * self.rank),
        )
        self.scale_gen = nn.Linear(emb_dim, self.rank)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor, task_emb: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.gn(self.shared_down(x)))  # (B, r, H, W)
        core = self.core_gen(task_emb).view(self.rank, self.rank, 1, 1).to(dtype=z.dtype)
        scale = torch.sigmoid(self.scale_gen(task_emb)).view(1, self.rank, 1, 1).to(dtype=z.dtype)
        u = F.gelu(F.conv2d(z, core)) * scale
        return x + self.gamma * self.shared_up(u)


class PolyhistorAdapterNet(nn.Module):
    """Polyhistor-style parameter-efficient hypernetwork MTL adapter baseline (Liu et al., NeurIPS 2022)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        tasks: Sequence[str] = ("cls", "seg", "det"),
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        has_mask: bool = True,
        adapter_rank: int = 32,
        emb_dim: int = 16,
        cls_hidden_dim: int = 256,
        cls_dropout: float = 0.2,
        seg_fpn_dim: int = 128,
        det_fpn_dim: int = 128,
        use_mask_guided_assign: bool = False,
    ) -> None:
        super().__init__()
        self.tasks = _validate_tasks(tasks, has_mask, num_seg_classes)
        self.has_mask = bool(has_mask)
        self.effective_mask_guided_assign = bool(use_mask_guided_assign) and self.has_mask
        self.backbone = build_backbone(backbone_name, pretrained=pretrained)
        channels = self.backbone.out_channels

        self.task_embs = nn.ParameterDict(
            {t: nn.Parameter(torch.randn(emb_dim) * 0.02) for t in self.tasks}
        )
        self.stage_adapters = nn.ModuleList(
            [
                _PolyhistorStageAdapter(
                    c_s,
                    rank=compute_stage_rank(adapter_rank, c_s, num_tasks=max(len(self.tasks), 1)),
                    emb_dim=emb_dim,
                )
                for c_s in channels
            ]
        )
        self.heads = _build_shared_heads(
            channels=channels,
            strides=self.backbone.strides,
            tasks=self.tasks,
            num_cls_classes=num_cls_classes,
            num_seg_classes=num_seg_classes,
            num_det_classes=num_det_classes,
            cls_hidden_dim=cls_hidden_dim,
            cls_dropout=cls_dropout,
            seg_fpn_dim=seg_fpn_dim,
            det_fpn_dim=det_fpn_dim,
            use_mask_guided_assign=self.effective_mask_guided_assign,
        )

    def get_backbone_stage_params(self, trainable_only: bool = True) -> Dict[str, List[nn.Parameter]]:
        return self.backbone.get_stage_param_groups(trainable_only=trainable_only)

    def get_task_specific_params(self, task: str) -> List[nn.Parameter]:
        params = [self.task_embs[task]] if self.task_embs[task].requires_grad else []
        params.extend(p for p in self.heads[task].parameters() if p.requires_grad)
        return params

    def get_adapter_param_stats(self) -> Dict[str, Any]:
        bb_n = sum(p.numel() for p in self.backbone.parameters())
        adp_n = sum(p.numel() for p in self.stage_adapters.parameters()) + sum(
            p.numel() for p in self.task_embs.parameters()
        )
        head_n = sum(p.numel() for p in self.heads.parameters())
        return {
            "backbone_params": bb_n,
            "adapter_params": adp_n,
            "adapter_ratio_pct": (100.0 * adp_n / bb_n) if bb_n > 0 else 0.0,
            "head_params": head_n,
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, x: torch.Tensor, return_diagnostics: bool = False) -> Dict[str, Any]:
        target_hw = (int(x.shape[2]), int(x.shape[3]))
        shared_feats = self.backbone(x)
        task_feats: Dict[str, List[torch.Tensor]] = {t: [] for t in self.tasks}

        for s_idx, f_s in enumerate(shared_feats):
            adapter = self.stage_adapters[s_idx]
            for t in self.tasks:
                task_feats[t].append(adapter(f_s, self.task_embs[t]))

        outputs: Dict[str, Any] = {"l_orth": torch.zeros((), device=x.device, dtype=torch.float32)}
        if "cls" in self.tasks:
            outputs["cls"] = self.heads["cls"](task_feats["cls"])
        if "seg" in self.tasks:
            outputs["seg"] = self.heads["seg"](task_feats["seg"], target_hw=target_hw)
        if "det" in self.tasks:
            outputs["det"] = self.heads["det"](task_feats["det"])
        if return_diagnostics:
            det_feats = {t: [f.detach() for f in task_feats[t]] for t in self.tasks}
            outputs["diagnostics"] = {
                "task_output_feats": det_feats,
                "adapter_deltas": None,
                "decoupled_low_rank": det_feats,
                "haar_high_freq": None,
            }
        return outputs


def build_mtl_model(cfg: Dict[str, Any]) -> nn.Module:
    """Unified model builder for DC-MTNet and all E1/E2 architecture & attention baselines."""
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    heads_cfg = model_cfg.get("heads", {})
    cls_cfg = heads_cfg.get("cls", {})
    seg_cfg = heads_cfg.get("seg", {})
    det_cfg = heads_cfg.get("det", {})
    adapter_cfg = model_cfg.get("adapter", {})

    name = str(model_cfg.get("name", "dc_mtnet")).strip().lower()
    has_mask = bool(data_cfg.get("has_mask", True))
    default_tasks = ["cls", "seg", "det"] if has_mask else ["cls", "det"]
    tasks = model_cfg.get("tasks", default_tasks)

    if name == "dc_mtnet":
        return build_model(cfg)
    if name == "hard_sharing":
        sub = {
            **cfg,
            "model": {
                **model_cfg,
                "adapter": {**adapter_cfg, "type": "none", "use_gcti": False, "orth_weight": 0.0},
            },
        }
        return build_model(sub)
    if name == "residual_adapters":
        sub = {
            **cfg,
            "model": {
                **model_cfg,
                "adapter": {**adapter_cfg, "type": "residual", "use_gcti": False, "orth_weight": 0.0},
            },
        }
        return build_model(sub)

    common_kwargs = dict(
        backbone_name=model_cfg.get("backbone", "convnext_tiny"),
        pretrained=bool(model_cfg.get("pretrained", True)),
        tasks=tasks,
        num_cls_classes=int(data_cfg.get("num_cls_classes", 3)),
        num_seg_classes=int(data_cfg.get("num_seg_classes", 4 if has_mask else 0)),
        num_det_classes=int(data_cfg.get("num_det_classes", 3)),
        has_mask=has_mask,
        cls_hidden_dim=int(cls_cfg.get("hidden_dim", 256)),
        cls_dropout=float(cls_cfg.get("dropout", 0.2)),
        seg_fpn_dim=int(seg_cfg.get("fpn_dim", 128)),
        det_fpn_dim=int(det_cfg.get("fpn_dim", 128)),
        use_mask_guided_assign=bool(det_cfg.get("use_mask_guided_assign", False)),
    )

    if name == "mtan":
        return MTANNet(**common_kwargs, attn_dim=int(adapter_cfg.get("attn_dim", 64)))
    if name == "cross_stitch":
        return CrossStitchNet(**common_kwargs)
    if name == "polyhistor":
        return PolyhistorAdapterNet(
            **common_kwargs,
            adapter_rank=int(adapter_cfg.get("rank", 32)),
            emb_dim=int(adapter_cfg.get("emb_dim", 16)),
        )
    raise ValueError(
        f"Unsupported model.name '{name}'. Choose from: "
        "dc_mtnet, hard_sharing, residual_adapters, mtan, cross_stitch, polyhistor"
    )
