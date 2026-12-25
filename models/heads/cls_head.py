# -*- coding: utf-8 -*-
"""Image-level multi-scale classification head (supports single-label, binary, and multi-label)."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClsHead(nn.Module):
    """Fuses Stage 3 and Stage 4 globally pooled decoupled features for defect classification."""

    def __init__(
        self,
        in_channels_s3: int,
        in_channels_s4: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        fused_dim = int(in_channels_s3) + int(in_channels_s4)
        self.mlp = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, self.num_classes),
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Accept 4-stage pyramid [F1, F2, F3, F4] -> logits (B, K_cls)."""
        p3 = F.adaptive_avg_pool2d(feats[2], 1).flatten(1)
        p4 = F.adaptive_avg_pool2d(feats[3], 1).flatten(1)
        return self.mlp(torch.cat([p3, p4], dim=1))
