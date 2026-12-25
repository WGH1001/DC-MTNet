# -*- coding: utf-8 -*-
"""Parameter-free differentiable 2D Haar Discrete Wavelet Transform (DWT & IDWT).

Strictly orthogonal, energy-preserving, AMP-safe, and supports arbitrary even/odd spatial sizes.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_haar_filters() -> torch.Tensor:
    """Create fixed 4-subband orthogonal 2D Haar wavelet kernels of shape (4, 1, 2, 2)."""
    ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
    hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
    hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
    return torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)


class HaarDWT2D(nn.Module):
    """Parameter-free differentiable 2D Haar DWT decomposing (B, C, H, W) into (LL, LH, HL, HH)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("filters", _build_haar_filters(), persistent=False)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        b, c, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            mode = "reflect" if (h > 1 and w > 1) else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

        hp, wp = x.shape[2], x.shape[3]
        filt = self.filters.to(dtype=x.dtype, device=x.device)
        x_flat = x.reshape(b * c, 1, hp, wp)
        sub = F.conv2d(x_flat, filt, stride=2)  # (B*C, 4, hp//2, wp//2)
        sub = sub.reshape(b, c, 4, hp // 2, wp // 2)
        ll, lh, hl, hh = sub.unbind(dim=2)
        return ll, lh, hl, hh, (h, w)


class HaarIDWT2D(nn.Module):
    """Parameter-free differentiable 2D Inverse Haar DWT reconstructing (B, C, H, W)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("filters", _build_haar_filters(), persistent=False)

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        b, c, hh_dim, hw_dim = ll.shape
        filt = self.filters.to(dtype=ll.dtype, device=ll.device)
        stacked = torch.stack([ll, lh, hl, hh], dim=2).reshape(b * c, 4, hh_dim, hw_dim)
        rec = F.conv_transpose2d(stacked, filt, stride=2)  # (B*C, 1, 2*hh_dim, 2*hw_dim)
        rec = rec.reshape(b, c, 2 * hh_dim, 2 * hw_dim)
        th, tw = target_hw
        return rec[:, :, :th, :tw].contiguous()
