# -*- coding: utf-8 -*-
"""Image-level classification loss supporting multiclass, binary, and multilabel defect modes."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    """Imbalance-aware classification loss evaluated in float32 for AMP stability."""

    def __init__(
        self,
        cls_mode: str = "multilabel",
        label_smoothing: float = 0.05,
        binary_label_smoothing: float = 0.02,
        pos_weight: Optional[Sequence[float] | float] = None,
    ) -> None:
        super().__init__()
        self.cls_mode = cls_mode.strip().lower()
        self.label_smoothing = float(label_smoothing)
        self.binary_label_smoothing = float(binary_label_smoothing)
        if pos_weight is not None:
            pw = torch.tensor(pos_weight, dtype=torch.float32)
            if pw.ndim == 0:
                pw = pw.unsqueeze(0)
            self.register_buffer("pos_weight", pw)
        else:
            self.pos_weight: Optional[torch.Tensor] = None

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits_f = logits.float()
        if self.cls_mode in ("multiclass", "multiclass_with_normal"):
            loss = F.cross_entropy(
                logits_f,
                targets.long().reshape(-1),
                label_smoothing=self.label_smoothing,
            )
        elif self.cls_mode == "binary":
            logits_b = logits_f.reshape(-1, 1)
            raw_t = targets.float().reshape(-1, 1)
            sample_w: Optional[torch.Tensor] = None
            if self.pos_weight is not None:
                pw = self.pos_weight.to(device=logits_b.device, dtype=torch.float32).reshape(1, -1)
                sample_w = torch.where(raw_t > 0.5, pw.expand_as(raw_t), torch.ones_like(raw_t))
            if self.binary_label_smoothing > 0.0:
                eps = self.binary_label_smoothing
                smooth_t = raw_t * (1.0 - eps) + 0.5 * eps
            else:
                smooth_t = raw_t
            loss = F.binary_cross_entropy_with_logits(logits_b, smooth_t, weight=sample_w)
        elif self.cls_mode == "multilabel":
            raw_t = targets.float()
            sample_w = None
            if self.pos_weight is not None:
                pw = self.pos_weight.to(device=logits_f.device, dtype=torch.float32).reshape(1, -1)
                sample_w = torch.where(raw_t > 0.5, pw.expand_as(raw_t), torch.ones_like(raw_t))
            if self.binary_label_smoothing > 0.0:
                eps = self.binary_label_smoothing
                smooth_t = raw_t * (1.0 - eps) + 0.5 * eps
            else:
                smooth_t = raw_t
            loss = F.binary_cross_entropy_with_logits(logits_f, smooth_t, weight=sample_w)
        else:
            raise ValueError(f"Unsupported cls_mode: '{self.cls_mode}'")

        return loss, {"cls_loss": float(loss.detach().item())}
