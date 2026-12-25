# -*- coding: utf-8 -*-
"""Task head module exports."""

from models.heads.cls_head import ClsHead
from models.heads.fcos_head import DEFAULT_LEVEL_RANGES, FCOSLiteHead
from models.heads.seg_head import SegFPNHead

__all__ = [
    "ClsHead",
    "SegFPNHead",
    "FCOSLiteHead",
    "DEFAULT_LEVEL_RANGES",
]
