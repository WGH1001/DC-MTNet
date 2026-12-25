# -*- coding: utf-8 -*-
"""Plug-in multi-scale backbones (ConvNeXt-Tiny, Swin-Tiny, ResNet34, MobileNetV3-Large)."""

from __future__ import annotations

from typing import Dict, List, Type

import torch
import torch.nn as nn
from torchvision import models

from models.backbones.base import BaseBackbone


class ConvNeXtTinyBackbone(BaseBackbone):
    """ConvNeXt-Tiny 4-stage backbone outputting NCHW channels [96, 192, 384, 768]."""

    backbone_name = "convnext_tiny"
    out_channels = [96, 192, 384, 768]
    strides = [4, 8, 16, 32]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        raw = models.convnext_tiny(weights=weights)
        # features: 0(stem s4),1(st1), 2(ds s8),3(st2), 4(ds s16),5(st3), 6(ds s32),7(st4)
        self.stage1 = nn.Sequential(raw.features[0], raw.features[1])
        self.stage2 = nn.Sequential(raw.features[2], raw.features[3])
        self.stage3 = nn.Sequential(raw.features[4], raw.features[5])
        self.stage4 = nn.Sequential(raw.features[6], raw.features[7])

    def _stage_modules(self) -> Dict[str, nn.Module]:
        return {
            "stage1": self.stage1,
            "stage2": self.stage2,
            "stage3": self.stage3,
            "stage4": self.stage4,
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class SwinTinyBackbone(BaseBackbone):
    """Swin-Tiny 4-stage backbone outputting NCHW channels [96, 192, 384, 768] (arbitrary H, W)."""

    backbone_name = "swin_tiny"
    out_channels = [96, 192, 384, 768]
    strides = [4, 8, 16, 32]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        raw = models.swin_t(weights=weights)
        # features: 0(patch4),1(st1), 2(pm),3(st2), 4(pm),5(st3), 6(pm),7(st4) + final raw.norm
        self.stage1 = nn.Sequential(raw.features[0], raw.features[1])
        self.stage2 = nn.Sequential(raw.features[2], raw.features[3])
        self.stage3 = nn.Sequential(raw.features[4], raw.features[5])
        # Keep pretrained final LayerNorm inside stage4 so every pretrained norm param is covered
        self.stage4 = nn.Sequential(raw.features[6], raw.features[7], raw.norm)

    def _stage_modules(self) -> Dict[str, nn.Module]:
        return {
            "stage1": self.stage1,
            "stage2": self.stage2,
            "stage3": self.stage3,
            "stage4": self.stage4,
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        h1 = self.stage1(x)   # (B, H/4, W/4, 96)
        h2 = self.stage2(h1)  # (B, H/8, W/8, 192)
        h3 = self.stage3(h2)  # (B, H/16, W/16, 384)
        h4 = self.stage4(h3)  # (B, H/32, W/32, 768)
        return [
            h1.permute(0, 3, 1, 2).contiguous(),
            h2.permute(0, 3, 1, 2).contiguous(),
            h3.permute(0, 3, 1, 2).contiguous(),
            h4.permute(0, 3, 1, 2).contiguous(),
        ]


class ResNet34Backbone(BaseBackbone):
    """ResNet34 4-stage backbone outputting NCHW channels [64, 128, 256, 512]."""

    backbone_name = "resnet34"
    out_channels = [64, 128, 256, 512]
    strides = [4, 8, 16, 32]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        raw = models.resnet34(weights=weights)
        self.stage1 = nn.Sequential(raw.conv1, raw.bn1, raw.relu, raw.maxpool, raw.layer1)
        self.stage2 = raw.layer2
        self.stage3 = raw.layer3
        self.stage4 = raw.layer4

    def _stage_modules(self) -> Dict[str, nn.Module]:
        return {
            "stage1": self.stage1,
            "stage2": self.stage2,
            "stage3": self.stage3,
            "stage4": self.stage4,
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


class MobileNetV3LargeBackbone(BaseBackbone):
    """MobileNetV3-Large 4-stage backbone outputting NCHW channels [24, 40, 112, 960]."""

    backbone_name = "mobilenet_v3_large"
    out_channels = [24, 40, 112, 960]
    strides = [4, 8, 16, 32]

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        raw = models.mobilenet_v3_large(weights=weights)
        feats = list(raw.features.children())
        # Verified strides: [:4]->s4(24), [4:7]->s8(40), [7:13]->s16(112), [13:17]->s32(960)
        self.stage1 = nn.Sequential(*feats[:4])
        self.stage2 = nn.Sequential(*feats[4:7])
        self.stage3 = nn.Sequential(*feats[7:13])
        self.stage4 = nn.Sequential(*feats[13:17])

    def _stage_modules(self) -> Dict[str, nn.Module]:
        return {
            "stage1": self.stage1,
            "stage2": self.stage2,
            "stage3": self.stage3,
            "stage4": self.stage4,
        }

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return [f1, f2, f3, f4]


BACKBONE_REGISTRY: Dict[str, Type[BaseBackbone]] = {
    "convnext_tiny": ConvNeXtTinyBackbone,
    "swin_tiny": SwinTinyBackbone,
    "resnet34": ResNet34Backbone,
    "mobilenet_v3_large": MobileNetV3LargeBackbone,
}


def build_backbone(name: str, pretrained: bool = True) -> BaseBackbone:
    """Build one of the 4 supported multi-scale backbones and verify 100% stage parameter coverage."""
    key = name.strip().lower()
    if key not in BACKBONE_REGISTRY:
        raise ValueError(f"Unsupported backbone '{name}'. Choose from: {list(BACKBONE_REGISTRY.keys())}")
    backbone = BACKBONE_REGISTRY[key](pretrained=pretrained)
    backbone.verify_stage_param_coverage()
    return backbone
