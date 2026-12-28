# -*- coding: utf-8 -*-
"""Global confusion-matrix semantic segmentation metrics (mIoU, Macro-Dice, fg-mIoU, fg-Dice)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch


def compute_sample_fg_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    num_classes: int,
) -> float:
    """Compute micro-averaged per-sample foreground Dice across all foreground classes in [0, 1].

    Micro-averaging over foreground classes avoids the -50% cliff caused by a single-pixel
    false positive on an absent foreground class. Returns 1.0 when both GT and pred have
    zero foreground pixels.
    """
    c_eff = 2 if num_classes == 1 else int(num_classes)
    inter = 0
    denom = 0
    for c in range(1, c_eff):
        p = pred_mask == c
        g = gt_mask == c
        p_sum = int(p.sum())
        g_sum = int(g.sum())
        if p_sum == 0 and g_sum == 0:
            continue
        inter += int(np.logical_and(p, g).sum())
        denom += p_sum + g_sum
    if denom == 0:
        # Both GT and pred have zero foreground pixels -> exact true-negative match
        return 1.0
    return float((2.0 * inter) / float(denom))


class SegmentationMeter:
    """Accumulates global pixel confusion matrix across an entire split (no per-image inflation)."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = int(num_classes)
        self.c_eff = 2 if self.num_classes == 1 else self.num_classes
        self.conf_mat = np.zeros((self.c_eff, self.c_eff), dtype=np.int64)

    def reset(self) -> None:
        self.conf_mat.fill(0)

    def predict_masks(self, logits: torch.Tensor) -> np.ndarray:
        """Convert raw segmentation logits to integer class mask predictions (B, H, W)."""
        if self.num_classes == 1:
            return (torch.sigmoid(logits.detach().float()) >= 0.5).squeeze(1).to(torch.int64).cpu().numpy()
        return logits.detach().argmax(dim=1).to(torch.int64).cpu().numpy()

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        preds = self.predict_masks(logits)
        gt = targets.detach().to(torch.int64).cpu().numpy()
        if self.num_classes == 1:
            gt = (gt > 0).astype(np.int64)
        else:
            gt = np.clip(gt, 0, self.c_eff - 1)

        idx = gt.reshape(-1) * self.c_eff + preds.reshape(-1)
        counts = np.bincount(idx, minlength=self.c_eff * self.c_eff)
        self.conf_mat += counts.reshape(self.c_eff, self.c_eff)
        return preds

    def compute(self) -> Dict[str, object]:
        cm = self.conf_mat.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        iou_denom = tp + fp + fn
        dice_denom = 2.0 * tp + fp + fn

        per_class_iou = np.where(iou_denom > 0, tp / np.maximum(iou_denom, 1.0), np.nan)
        per_class_dice = np.where(dice_denom > 0, (2.0 * tp) / np.maximum(dice_denom, 1.0), np.nan)

        valid_all = ~np.isnan(per_class_iou)
        valid_fg = ~np.isnan(per_class_iou[1:])

        miou = float(np.nanmean(per_class_iou)) if bool(valid_all.any()) else 0.0
        macro_dice = float(np.nanmean(per_class_dice)) if bool(valid_all.any()) else 0.0
        fg_miou = float(np.nanmean(per_class_iou[1:])) if bool(valid_fg.any()) else 0.0
        fg_dice = float(np.nanmean(per_class_dice[1:])) if bool(valid_fg.any()) else 0.0

        return {
            "fg_iou": fg_miou,
            "fg_mIoU": fg_miou,
            "fg_dice": fg_dice,
            "mIoU": miou,
            "macro_dice": macro_dice,
            "per_class_iou": [0.0 if np.isnan(v) else float(v) for v in per_class_iou],
            "per_class_dice": [0.0 if np.isnan(v) else float(v) for v in per_class_dice],
        }
