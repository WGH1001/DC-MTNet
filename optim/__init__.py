# -*- coding: utf-8 -*-
"""Multi-task optimization: Innovation 2 (LCGR + UDW) and SOTA baselines."""

from optim.grad_rectifier import (
    BaseGradRectifier,
    CAGradRectifier,
    LayerwiseGradRectifier,
    PCGradRectifier,
    build_grad_rectifier,
)
from optim.task_weighting import (
    BaseTaskWeighter,
    DynamicWeightAverage,
    EqualWeighter,
    GradNormWeighter,
    RelativeProgressWeighter,
    UncertaintyDifficultyWeighter,
    UncertaintyWeighter,
    build_task_weighter,
)

__all__ = [
    "BaseTaskWeighter",
    "EqualWeighter",
    "UncertaintyWeighter",
    "DynamicWeightAverage",
    "RelativeProgressWeighter",
    "UncertaintyDifficultyWeighter",
    "GradNormWeighter",
    "build_task_weighter",
    "BaseGradRectifier",
    "LayerwiseGradRectifier",
    "PCGradRectifier",
    "CAGradRectifier",
    "build_grad_rectifier",
]
