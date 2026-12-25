# -*- coding: utf-8 -*-
"""Pixel-level segmentation loss (Focal + all-negative-safe SoftDice) for industrial defects."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationLoss(nn.Module):
    """Combined Focal + SoftDice loss safe for all-negative batches and missing foreground classes.

    - Supports binary segmentation (num_classes == 1, e.g. KolektorSDD2) and
      multi-class segmentation (num_classes >= 2, e.g. NEU-Seg, MT, Severstal).
    - When a foreground class is absent from the current batch, multi-class SoftDice averages
      strictly over present foreground classes.
    - When NO foreground pixels exist in the entire batch (common in KolektorSDD2 / Severstal),
      SoftDice smoothly falls back to background Dice in [0, 1] to penalize false positives
      with bounded, finite, graph-connected gradients and zero NaN risk.
    """

    def __init__(
        self,
        num_classes: int,
        focal_gamma: float = 2.0,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.focal_gamma = float(focal_gamma)
        self.focal_weight = float(focal_weight)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits_f = logits.float()

        if self.num_classes == 1:
            t_fg = (targets > 0).float().unsqueeze(1)  # (B, 1, H, W)
            bce = F.binary_cross_entropy_with_logits(logits_f, t_fg, reduction="none")
            pt = torch.exp(-bce)
            focal = ((1.0 - pt).pow(self.focal_gamma) * bce).mean()

            probs = torch.sigmoid(logits_f)
            if bool((t_fg > 0.5).any()):
                inter = (probs * t_fg).sum()
                dice = 1.0 - (2.0 * inter + self.smooth) / (probs.sum() + t_fg.sum() + self.smooth)
            else:
                # All-negative batch: background Dice smoothly penalizes false-positive probability
                p_bg = 1.0 - probs
                n_pix = float(p_bg.numel())
                dice = 1.0 - (2.0 * p_bg.sum() + self.smooth) / (p_bg.sum() + n_pix + self.smooth)
        else:
            targets_l = targets.long().clamp(0, self.num_classes - 1)
            ce = F.cross_entropy(logits_f, targets_l, reduction="none")
            pt = torch.exp(-ce)
            focal = ((1.0 - pt).pow(self.focal_gamma) * ce).mean()

            probs = F.softmax(logits_f, dim=1)
            one_hot = F.one_hot(targets_l, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

            fg_probs = probs[:, 1:]      # (B, C-1, H, W)
            fg_targets = one_hot[:, 1:]  # (B, C-1, H, W)
            fg_gt_sum = fg_targets.sum(dim=(0, 2, 3))  # (C-1,)
            present = fg_gt_sum > 0.5

            if bool(present.any()):
                inter = (fg_probs * fg_targets).sum(dim=(0, 2, 3))
                pred_sum = fg_probs.sum(dim=(0, 2, 3))
                per_cls_dice = 1.0 - (2.0 * inter + self.smooth) / (pred_sum + fg_gt_sum + self.smooth)
                dice = per_cls_dice[present].mean()
            else:
                # All-negative batch: background Dice on class 0 stays in [0, 1] with bounded grad
                p_bg = probs[:, 0]
                n_pix = float(p_bg.numel())
                dice = 1.0 - (2.0 * p_bg.sum() + self.smooth) / (p_bg.sum() + n_pix + self.smooth)

        total = self.focal_weight * focal + self.dice_weight * dice
        return total, {
            "seg_loss": float(total.detach().item()),
            "seg_focal": float(focal.detach().item()),
            "seg_dice": float(dice.detach().item()),
        }
