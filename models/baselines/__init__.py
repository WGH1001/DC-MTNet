# -*- coding: utf-8 -*-
"""Baseline MTL architectures and plug-in attention replacement modules."""

from models.baselines.attentions import (
    ATTENTION_REGISTRY,
    AttentionTaskAdapter,
    CBAMBlock,
    CoordAttBlock,
    ECABlock,
    SEBlock,
    SimAMBlock,
)
from models.baselines.mtl_architectures import (
    CrossStitchNet,
    MTANNet,
    PolyhistorAdapterNet,
    build_mtl_model,
)

__all__ = [
    "ATTENTION_REGISTRY",
    "AttentionTaskAdapter",
    "SEBlock",
    "ECABlock",
    "CBAMBlock",
    "CoordAttBlock",
    "SimAMBlock",
    "MTANNet",
    "CrossStitchNet",
    "PolyhistorAdapterNet",
    "build_mtl_model",
]
