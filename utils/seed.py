# -*- coding: utf-8 -*-
"""Deterministic seeding and RNG state management utilities for DC-MTNet."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass


def seed_worker(worker_id: int) -> None:
    """Deterministic worker_init_fn for PyTorch DataLoader (OpenCV & Albumentations fork-safe)."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass

    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        ds = worker_info.dataset
        transform = getattr(ds, "transform", None)
        if transform is not None and hasattr(transform, "set_seed"):
            transform.set_seed(int(worker_seed))
        elif hasattr(ds, "base_ds"):
            base_tf = getattr(ds.base_ds, "transform", None)
            if base_tf is not None and hasattr(base_tf, "set_seed"):
                base_tf.set_seed(int(worker_seed))


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded torch.Generator for deterministic DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def _to_cpu_byte_tensor(t: Any) -> torch.Tensor:
    """Coerce saved RNG state into a CPU uint8 ByteTensor as required by PyTorch RNG APIs."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().to(dtype=torch.uint8)
    return torch.tensor(t, dtype=torch.uint8, device="cpu")


def get_rng_state() -> Dict[str, Any]:
    """Capture full CPU/CUDA/Python/NumPy RNG states for exact checkpoint resume."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: Dict[str, Any]) -> None:
    """Restore full CPU/CUDA/Python/NumPy RNG states from checkpoint."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(_to_cpu_byte_tensor(state["torch_cpu"]))
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        cuda_states = [_to_cpu_byte_tensor(s) for s in state["torch_cuda_all"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
