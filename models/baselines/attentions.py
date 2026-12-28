# -*- coding: utf-8 -*-
"""Plug-in attention replacement baselines (SE, ECA, CBAM, CA, SimAM) and Residual Adapter for E2 ablation."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (Hu et al., CVPR 2018)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(F.adaptive_avg_pool2d(x, 1))
        return x * w


class ECABlock(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020)."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        k = max(3, k)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        w = torch.sigmoid(self.conv(y)).transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        return x * w


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (Woo et al., ECCV 2018)."""

    def __init__(self, channels: int, reduction: int = 4, spatial_kernel: int = 7) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * torch.sigmoid(avg_out + max_out)

        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.amax(dim=1, keepdim=True)
        w_s = torch.sigmoid(self.spatial(torch.cat([avg_s, max_s], dim=1)))
        return x * w_s


class CoordAttBlock(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn = _gn(mid)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                         # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)     # (B, C, W, 1)
        y = F.hardswish(self.gn(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class SimAMBlock(nn.Module):
    """Parameter-free Simple Attention Module (Yang et al., ICML 2021)."""

    def __init__(self, e_lambda: float = 1e-4) -> None:
        super().__init__()
        self.e_lambda = float(e_lambda)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        n = max(h * w - 1, 1)
        x_f = x.float()
        d = (x_f - x_f.mean(dim=(2, 3), keepdim=True)).pow(2)
        v = d.sum(dim=(2, 3), keepdim=True) / float(n)
        energy_inv = d / (4.0 * (v + self.e_lambda)) + 0.5
        return (x_f * torch.sigmoid(energy_inv)).to(dtype=x.dtype)


ATTENTION_REGISTRY = {
    "se": SEBlock,
    "eca": ECABlock,
    "cbam": CBAMBlock,
    "ca": CoordAttBlock,
    "simam": SimAMBlock,
}


class AttentionTaskAdapter(nn.Module):
    """Low-rank task adapter replacing FODA's Haar+Strip with SE/ECA/CBAM/CA/SimAM or plain Residual."""

    def __init__(
        self,
        in_channels: int,
        rank: int,
        attn_type: str = "residual",
        init_scale: float = 0.01,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.rank = int(rank)
        self.attn_type = attn_type.strip().lower()

        self.down_proj = nn.Sequential(
            nn.Conv2d(self.in_channels, self.rank, kernel_size=1, bias=False),
            _gn(self.rank),
            nn.GELU(),
        )
        self.dw_conv = nn.Conv2d(
            self.rank, self.rank, kernel_size=3, padding=1, groups=self.rank, bias=False
        )
        if self.attn_type == "residual":
            self.attn: nn.Module = nn.Identity()
        elif self.attn_type == "simam":
            self.attn = SimAMBlock()
        elif self.attn_type in ATTENTION_REGISTRY:
            self.attn = ATTENTION_REGISTRY[self.attn_type](self.rank)
        else:
            raise ValueError(
                f"Unsupported attn_type '{attn_type}'. Choose from: residual, {list(ATTENTION_REGISTRY.keys())}"
            )

        self.up_proj = nn.Conv2d(self.rank, self.in_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.up_proj.weight, a=5**0.5)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def encode_low_rank(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.down_proj(x)
        u = z + self.attn(self.dw_conv(z))
        return u, None

    def decode_up(self, u: torch.Tensor) -> torch.Tensor:
        return self.gamma * self.up_proj(u)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, _ = self.encode_low_rank(x)
        return x + self.decode_up(u)
