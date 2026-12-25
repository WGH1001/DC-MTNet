# -*- coding: utf-8 -*-
"""Abstract base class for unified 4-stage multi-scale shared backbones."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

STAGE_NAMES: Tuple[str, str, str, str] = ("stage1", "stage2", "stage3", "stage4")


class BaseBackbone(nn.Module, ABC):
    """Unified interface for 4-stage [stride 4, 8, 16, 32] NCHW feature extractors."""

    backbone_name: str = "base"
    out_channels: List[int] = []
    strides: List[int] = [4, 8, 16, 32]

    @abstractmethod
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract 4-stage NCHW feature pyramid [F1, F2, F3, F4]."""

    @abstractmethod
    def _stage_modules(self) -> Dict[str, nn.Module]:
        """Return ordered mapping {'stage1': m1, 'stage2': m2, 'stage3': m3, 'stage4': m4}."""

    def get_stage_param_groups(self, trainable_only: bool = True) -> Dict[str, List[nn.Parameter]]:
        """Partition all backbone parameters into 4 disjoint stage groups for LCGR."""
        groups: Dict[str, List[nn.Parameter]] = {}
        stage_mods = self._stage_modules()
        for name in STAGE_NAMES:
            mod = stage_mods[name]
            params = [p for p in mod.parameters() if (not trainable_only or p.requires_grad)]
            groups[name] = params
        return groups

    def verify_stage_param_coverage(self) -> Dict[str, int]:
        """Strictly assert 100% coverage of requires_grad=True params with zero overlap across stages."""
        groups = self.get_stage_param_groups(trainable_only=True)
        if tuple(groups.keys()) != STAGE_NAMES:
            raise AssertionError(f"Expected stage keys {STAGE_NAMES}, got {tuple(groups.keys())}")

        seen_ids: Dict[int, str] = {}
        counts: Dict[str, int] = {}
        for st_name, params in groups.items():
            counts[st_name] = sum(p.numel() for p in params)
            for p in params:
                pid = id(p)
                if pid in seen_ids:
                    raise AssertionError(
                        f"Duplicate shared parameter between '{seen_ids[pid]}' and '{st_name}' "
                        f"in backbone '{self.backbone_name}'"
                    )
                seen_ids[pid] = st_name

        all_trainable = {id(p): name for name, p in self.named_parameters() if p.requires_grad}
        missing = [name for pid, name in all_trainable.items() if pid not in seen_ids]
        extra = [pid for pid in seen_ids if pid not in all_trainable]

        if missing:
            raise AssertionError(
                f"Backbone '{self.backbone_name}' has trainable params NOT assigned to any stage: {missing}"
            )
        if extra:
            raise AssertionError(
                f"Backbone '{self.backbone_name}' has stage params not owned by backbone module: {len(extra)}"
            )
        return counts
