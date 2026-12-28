# -*- coding: utf-8 -*-
"""Image-level multi-scale classification head (supports single-label, binary, and multi-label)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClsHead(nn.Module):
    """Fuses all 4 backbone stages (or legacy Stage 3+4 fallback) via GAP for defect classification.

    Connecting all 4 stages ensures Stage 1-2 cls adapters and GCTI gates receive active gradients
    and capture fine micro-defect cues alongside high-level semantics.
    """

    def __init__(
        self,
        in_channels: Optional[Sequence[int]] = None,
        num_classes: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        in_channels_s3: Optional[int] = None,
        in_channels_s4: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        if in_channels is not None:
            self.stage_indices: List[int] = list(range(len(in_channels)))
            fused_dim = int(sum(int(c) for c in in_channels))
        elif in_channels_s3 is not None and in_channels_s4 is not None:
            self.stage_indices = [2, 3]
            fused_dim = int(in_channels_s3) + int(in_channels_s4)
        else:
            raise ValueError("ClsHead requires either `in_channels` (4-stage sequence) or (`in_channels_s3`, `in_channels_s4`).")

        self.mlp = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), self.num_classes),
        )

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """Accept 4-stage pyramid [F1, F2, F3, F4] -> logits (B, K_cls)."""
        pooled = [F.adaptive_avg_pool2d(feats[idx], 1).flatten(1) for idx in self.stage_indices]
        return self.mlp(torch.cat(pooled, dim=1))
