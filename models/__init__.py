# -*- coding: utf-8 -*-
"""Top-level models package exporting DC-MTNet and all E1/E2 baseline architectures."""

from models.baselines.mtl_architectures import (
    CrossStitchNet,
    MTANNet,
    PolyhistorAdapterNet,
    build_mtl_model,
)
from models.mtl_net import DCMTNet, VALID_TASKS, build_model

__all__ = [
    "DCMTNet",
    "VALID_TASKS",
    "build_model",
    "build_mtl_model",
    "MTANNet",
    "CrossStitchNet",
    "PolyhistorAdapterNet",
]
