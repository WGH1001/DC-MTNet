# -*- coding: utf-8 -*-
"""Unified multi-task loss bundle mapping active tasks to imbalance-aware task losses."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from losses.cls_loss import ClassificationLoss
from losses.det_loss import FCOSDetectionLoss
from losses.seg_loss import SegmentationLoss


class MultiTaskLossBundle(nn.Module):
    """Computes raw per-task losses for all active tasks in a single clean call."""

    def __init__(
        self,
        tasks: Sequence[str],
        cls_mode: str = "multilabel",
        num_seg_classes: int = 4,
        cls_label_smoothing: float = 0.05,
        cls_binary_label_smoothing: float = 0.02,
        cls_pos_weight: Any = None,
        seg_focal_gamma: float = 2.0,
        seg_focal_weight: float = 1.0,
        seg_dice_weight: float = 1.0,
        seg_dice_smooth: float = 1.0,
        det_focal_alpha: float = 0.25,
        det_focal_gamma: float = 2.0,
        det_cls_weight: float = 1.0,
        det_reg_weight: float = 1.0,
        det_ctr_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.tasks: List[str] = [t.strip().lower() for t in tasks]
        self.cls_loss_fn = (
            ClassificationLoss(
                cls_mode=cls_mode,
                label_smoothing=cls_label_smoothing,
                binary_label_smoothing=cls_binary_label_smoothing,
                pos_weight=cls_pos_weight,
            )
            if "cls" in self.tasks
            else None
        )
        self.seg_loss_fn = (
            SegmentationLoss(
                num_classes=num_seg_classes,
                focal_gamma=seg_focal_gamma,
                focal_weight=seg_focal_weight,
                dice_weight=seg_dice_weight,
                smooth=seg_dice_smooth,
            )
            if "seg" in self.tasks
            else None
        )
        self.det_loss_fn = (
            FCOSDetectionLoss(
                focal_alpha=det_focal_alpha,
                focal_gamma=det_focal_gamma,
                cls_weight=det_cls_weight,
                reg_weight=det_reg_weight,
                ctr_weight=det_ctr_weight,
            )
            if "det" in self.tasks
            else None
        )

    def forward(
        self,
        outputs: Dict[str, Any],
        batch: Dict[str, Any],
        model: nn.Module,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        raw_losses: Dict[str, torch.Tensor] = {}
        logs: Dict[str, float] = {}

        if "cls" in self.tasks and self.cls_loss_fn is not None:
            l_cls, sub = self.cls_loss_fn(outputs["cls"], batch["cls_targets"])
            raw_losses["cls"] = l_cls
            logs.update(sub)

        if "seg" in self.tasks and self.seg_loss_fn is not None:
            if batch.get("seg_masks") is None:
                raise ValueError("Task 'seg' is enabled, but batch['seg_masks'] is None.")
            l_seg, sub = self.seg_loss_fn(outputs["seg"], batch["seg_masks"])
            raw_losses["seg"] = l_seg
            logs.update(sub)

        if "det" in self.tasks and self.det_loss_fn is not None:
            fcos_head = model.heads["det"]
            l_det, sub = self.det_loss_fn(
                det_outputs=outputs["det"],
                fcos_head=fcos_head,
                gt_boxes_list=batch["det_boxes"],
                gt_labels_list=batch["det_labels"],
                gt_masks=batch.get("seg_masks"),
            )
            raw_losses["det"] = l_det
            logs.update(sub)

        if "l_orth" in outputs:
            logs["l_orth"] = float(outputs["l_orth"].detach().item())

        return raw_losses, logs


def build_loss_bundle(cfg: Dict[str, Any], tasks: Sequence[str]) -> MultiTaskLossBundle:
    """Instantiate MultiTaskLossBundle from resolved YAML config."""
    data_cfg = cfg.get("data", {})
    loss_cfg = cfg.get("loss", {})
    cls_cfg = loss_cfg.get("cls", {})
    seg_cfg = loss_cfg.get("seg", {})
    det_cfg = loss_cfg.get("det", {})

    return MultiTaskLossBundle(
        tasks=tasks,
        cls_mode=data_cfg.get("cls_mode", "multilabel"),
        num_seg_classes=int(data_cfg.get("num_seg_classes", 4)),
        cls_label_smoothing=float(cls_cfg.get("label_smoothing", 0.05)),
        cls_binary_label_smoothing=float(cls_cfg.get("binary_label_smoothing", 0.02)),
        cls_pos_weight=cls_cfg.get("pos_weight", data_cfg.get("cls_pos_weight", None)),
        seg_focal_gamma=float(seg_cfg.get("focal_gamma", 2.0)),
        seg_focal_weight=float(seg_cfg.get("focal_weight", 1.0)),
        seg_dice_weight=float(seg_cfg.get("dice_weight", 1.0)),
        seg_dice_smooth=float(seg_cfg.get("dice_smooth", 1.0)),
        det_focal_alpha=float(det_cfg.get("focal_alpha", 0.25)),
        det_focal_gamma=float(det_cfg.get("focal_gamma", 2.0)),
        det_cls_weight=float(det_cfg.get("cls_weight", 1.0)),
        det_reg_weight=float(det_cfg.get("reg_weight", 1.0)),
        det_ctr_weight=float(det_cfg.get("ctr_weight", 1.0)),
    )
