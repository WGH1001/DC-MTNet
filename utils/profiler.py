# -*- coding: utf-8 -*-
"""Efficiency profiling (Params, fvcore FLOPs, Peak VRAM, Batch=1 FPS) for E6 benchmark."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


class _ForwardTensorWrapper(nn.Module):
    """Wraps dict-output MTL models so fvcore FlopCountAnalysis receives clean Tensor outputs."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out = self.model(x)
        tensors = []
        if "cls" in out:
            tensors.append(out["cls"])
        if "seg" in out:
            tensors.append(out["seg"])
        if "det" in out:
            tensors.extend(out["det"]["cls_logits"])
            tensors.extend(out["det"]["reg_preds"])
            tensors.extend(out["det"]["ctr_logits"])
        return tuple(tensors)


@torch.no_grad()
def profile_model_efficiency(
    model: nn.Module,
    input_hw: Tuple[int, int] = (256, 256),
    device: Optional[torch.device] = None,
    warmup: int = 10,
    iters: int = 50,
) -> Dict[str, Any]:
    """Measure Params (M), fvcore FLOPs (G), Peak VRAM (MB), Latency (ms), and FPS (Batch=1)."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    was_training = model.training
    model.eval().to(dev)

    h, w = int(input_hw[0]), int(input_hw[1])
    dummy = torch.randn(1, 3, h, w, device=dev)

    if hasattr(model, "get_adapter_param_stats"):
        p_stats = model.get_adapter_param_stats()
        total_params = int(p_stats["total_params"])
        backbone_params = int(p_stats["backbone_params"])
        adapter_params = int(p_stats["adapter_params"])
        adapter_ratio_pct = float(p_stats["adapter_ratio_pct"])
    else:
        total_params = sum(p.numel() for p in model.parameters())
        backbone_params = total_params
        adapter_params = 0
        adapter_ratio_pct = 0.0

    # Primary FLOPs benchmark standardized on fvcore
    flops_g: Optional[float] = None
    flops_backend = "fvcore_unavailable"
    try:
        from fvcore.nn import FlopCountAnalysis

        wrapper = _ForwardTensorWrapper(model).eval()
        fca = FlopCountAnalysis(wrapper, (dummy,))
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        flops_g = float(fca.total()) / 1e9
        flops_backend = "fvcore"
    except ImportError:
        flops_g = None
        flops_backend = "fvcore_unavailable"

    # Peak VRAM & Batch=1 inference FPS
    use_cuda = dev.type == "cuda"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    for _ in range(max(1, int(warmup))):
        _ = model(dummy)
    if use_cuda:
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(max(1, int(iters))):
        _ = model(dummy)
    if use_cuda:
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / float(max(1, int(iters)))) * 1000.0
    fps = 1000.0 / max(latency_ms, 1e-9)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if use_cuda else 0.0
    )

    if was_training:
        model.train()

    return {
        "input_hw": [h, w],
        "device": str(dev),
        "total_params_m": total_params / 1e6,
        "backbone_params_m": backbone_params / 1e6,
        "adapter_params_m": adapter_params / 1e6,
        "adapter_ratio_pct": adapter_ratio_pct,
        "flops_g": flops_g,
        "flops_backend": flops_backend,
        "peak_vram_mb": peak_vram_mb,
        "latency_ms": latency_ms,
        "fps": fps,
    }
