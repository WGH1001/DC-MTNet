# -*- coding: utf-8 -*-
"""Lightweight multi-scale FPN semantic segmentation decoder head."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.adapters.foda import make_group_norm


class SegFPNHead(nn.Module):
    """Fuses 4-stage segmentation-adapted features into dense pixel-level logits (B, C_seg, H, W)."""

    def __init__(
        self,
        in_channels: Sequence[int],
        num_classes: int,
        fpn_dim: int = 128,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.fpn_dim = int(fpn_dim)

        self.laterals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(int(c), self.fpn_dim, kernel_size=1, bias=False),
                    make_group_norm(self.fpn_dim),
                    nn.GELU(),
                )
                for c in in_channels
            ]
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(self.fpn_dim * 4, self.fpn_dim, kernel_size=1, bias=False),
            nn.Conv2d(
                self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1, groups=self.fpn_dim, bias=False
            ),
            make_group_norm(self.fpn_dim),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(self.fpn_dim, self.num_classes, kernel_size=1, bias=True)

    def forward(self, feats: List[torch.Tensor], target_hw: Tuple[int, int]) -> torch.Tensor:
        """Accept 4-stage pyramid [F1, F2, F3, F4] -> seg_logits (B, C_seg, H, W)."""
        l1, l2, l3, l4 = [lat(f) for lat, f in zip(self.laterals, feats)]

        p4 = l4
        p3 = l3 + F.interpolate(p4, size=l3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = l2 + F.interpolate(p3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = l1 + F.interpolate(p2, size=l1.shape[-2:], mode="bilinear", align_corners=False)

        s1_hw = p1.shape[-2:]
        aligned = torch.cat(
            [
                p1,
                F.interpolate(p2, size=s1_hw, mode="bilinear", align_corners=False),
                F.interpolate(p3, size=s1_hw, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=s1_hw, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        logits_s4 = self.classifier(self.fuse(aligned))
        return F.interpolate(logits_s4, size=target_hw, mode="bilinear", align_corners=False)
