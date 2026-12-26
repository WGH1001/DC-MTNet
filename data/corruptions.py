# -*- coding: utf-8 -*-
"""Industrial-C pure-inference corruption suite (5 industrial corruptions x 5 severities).

Every corruption operates deterministically on uint8 RGB (H, W, 3) images given
(severity in 1..5, sample_idx, base_seed) so different models are evaluated on
bit-identical degraded test images without retraining.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import cv2
import numpy as np

CORRUPTION_TYPES: List[str] = [
    "gaussian_noise",
    "motion_defocus_blur",
    "illumination_shift",
    "random_occlusion",
    "low_res_jpeg",
]

SEVERITY_LEVELS: List[int] = [1, 2, 3, 4, 5]


def _check_severity(severity: int) -> int:
    s = int(severity)
    if s not in (1, 2, 3, 4, 5):
        raise ValueError(f"Severity must be an integer in [1, 5], got {severity}")
    return s


def _make_rng(base_seed: int, sample_idx: int, salt: int) -> np.random.Generator:
    seed_val = (int(base_seed) * 1000003 + int(sample_idx) * 9176 + int(salt)) % (2**32 - 1)
    return np.random.default_rng(seed_val)


def apply_gaussian_noise(img_rgb: np.ndarray, severity: int, sample_idx: int = 0, base_seed: int = 42) -> np.ndarray:
    """Sensor dark-current / low-light high-gain Gaussian noise."""
    s = _check_severity(severity)
    sigmas = [0.02, 0.05, 0.08, 0.12, 0.18]
    sigma = sigmas[s - 1]
    rng = _make_rng(base_seed, sample_idx, salt=101 + s)
    img_f = img_rgb.astype(np.float32) / 255.0
    noise = rng.normal(0.0, sigma, size=img_f.shape).astype(np.float32)
    out = np.clip(img_f + noise, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def _motion_blur_kernel(ksize: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    center = (ksize / 2.0 - 0.5, ksize / 2.0 - 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(kernel, rot_mat, (ksize, ksize))
    total = float(rotated.sum())
    if total <= 1e-8:
        rotated[ksize // 2, ksize // 2] = 1.0
        total = 1.0
    return rotated / total


def apply_motion_defocus_blur(
    img_rgb: np.ndarray, severity: int, sample_idx: int = 0, base_seed: int = 42
) -> np.ndarray:
    """High-speed production line motion jitter combined with mild optical defocus."""
    s = _check_severity(severity)
    ksizes = [3, 5, 7, 11, 15]
    defocus_sigmas = [0.4, 0.7, 1.0, 1.5, 2.2]
    k = ksizes[s - 1]
    rng = _make_rng(base_seed, sample_idx, salt=202 + s)
    angle = float(rng.uniform(0.0, 180.0))
    motion_k = _motion_blur_kernel(k, angle)
    blurred = cv2.filter2D(img_rgb, -1, motion_k, borderType=cv2.BORDER_REFLECT_101)
    defocus_k = max(3, (k // 2) | 1)
    out = cv2.GaussianBlur(blurred, (defocus_k, defocus_k), sigmaX=defocus_sigmas[s - 1])
    return out.astype(np.uint8)


def apply_illumination_shift(
    img_rgb: np.ndarray, severity: int, sample_idx: int = 0, base_seed: int = 42
) -> np.ndarray:
    """Workshop lamp aging contrast drop + directional metal specular glare/shadow."""
    s = _check_severity(severity)
    contrasts = [0.85, 0.70, 0.55, 0.42, 0.30]
    glare_amps = [0.08, 0.14, 0.22, 0.30, 0.38]
    gammas = [1.10, 1.25, 1.40, 1.60, 1.85]

    rng = _make_rng(base_seed, sample_idx, salt=303 + s)
    img_f = img_rgb.astype(np.float32) / 255.0
    h, w = img_f.shape[:2]

    # Contrast compression toward image mean
    mean_val = float(img_f.mean())
    alpha = contrasts[s - 1]
    shifted = (img_f - mean_val) * alpha + mean_val

    # Gamma drift (random brighten or darken direction determined per sample)
    gamma = gammas[s - 1] if rng.random() < 0.5 else (1.0 / gammas[s - 1])
    shifted = np.power(np.clip(shifted, 1e-6, 1.0), gamma)

    # Smooth metallic specular illumination gradient
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    cx = float(rng.uniform(-0.6, 0.6))
    cy = float(rng.uniform(-0.6, 0.6))
    glare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / 0.55) * glare_amps[s - 1]
    sign = 1.0 if rng.random() < 0.5 else -1.0
    out = np.clip(shifted + sign * glare[..., None], 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def apply_random_occlusion(
    img_rgb: np.ndarray, severity: int, sample_idx: int = 0, base_seed: int = 42
) -> np.ndarray:
    """Localized dust, water droplet, or oil smudge occlusion patches."""
    s = _check_severity(severity)
    area_ratios = [0.02, 0.05, 0.10, 0.15, 0.22]
    num_patches_map = [1, 2, 2, 3, 4]

    rng = _make_rng(base_seed, sample_idx, salt=404 + s)
    out = img_rgb.copy()
    h, w = out.shape[:2]
    total_area = h * w * area_ratios[s - 1]
    n_patches = num_patches_map[s - 1]
    per_area = total_area / float(n_patches)

    for _ in range(n_patches):
        aspect = float(rng.uniform(0.5, 2.0))
        ph = max(4, min(h - 1, int(round(np.sqrt(per_area / aspect)))))
        pw = max(4, min(w - 1, int(round(np.sqrt(per_area * aspect)))))
        y1 = int(rng.integers(0, max(1, h - ph + 1)))
        x1 = int(rng.integers(0, max(1, w - pw + 1)))
        # Realistic dark oil / bright dust smudge intensity
        fill_val = int(rng.integers(10, 50)) if rng.random() < 0.6 else int(rng.integers(190, 240))
        out[y1 : y1 + ph, x1 : x1 + pw, :] = fill_val

    return out


def apply_low_res_jpeg(img_rgb: np.ndarray, severity: int, sample_idx: int = 0, base_seed: int = 42) -> np.ndarray:
    """Edge camera bandwidth throttling: downsampling + JPEG compression artifacts."""
    s = _check_severity(severity)
    scales = [1.25, 1.5, 2.0, 2.5, 3.0]
    qualities = [75, 60, 45, 30, 18]

    h, w = img_rgb.shape[:2]
    down_w = max(8, int(round(w / scales[s - 1])))
    down_h = max(8, int(round(h / scales[s - 1])))

    small = cv2.resize(img_rgb, (down_w, down_h), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Encode/decode JPEG in BGR space via OpenCV
    bgr = cv2.cvtColor(up, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), qualities[s - 1]])
    if not ok:
        return up
    dec_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)


CORRUPTION_REGISTRY: Dict[str, Callable[[np.ndarray, int, int, int], np.ndarray]] = {
    "gaussian_noise": apply_gaussian_noise,
    "motion_defocus_blur": apply_motion_defocus_blur,
    "illumination_shift": apply_illumination_shift,
    "random_occlusion": apply_random_occlusion,
    "low_res_jpeg": apply_low_res_jpeg,
}


class CorruptionCallable:
    """Top-level picklable Industrial-C corruption transform safe across fork and spawn workers."""

    def __init__(self, corruption_type: str, severity: int, base_seed: int = 42) -> None:
        if corruption_type not in CORRUPTION_REGISTRY:
            raise ValueError(f"Unknown corruption '{corruption_type}'. Available: {CORRUPTION_TYPES}")
        self.corruption_type = str(corruption_type)
        self.severity = _check_severity(severity)
        self.base_seed = int(base_seed)

    def __call__(self, img_rgb: np.ndarray, sample_idx: int) -> np.ndarray:
        fn = CORRUPTION_REGISTRY[self.corruption_type]
        return fn(img_rgb, self.severity, sample_idx, self.base_seed)


def build_corruption_fn(
    corruption_type: str,
    severity: int,
    base_seed: int = 42,
) -> CorruptionCallable:
    """Build a deterministic, picklable per-sample corruption hook for IndustrialMultiTaskDataset."""
    return CorruptionCallable(corruption_type=corruption_type, severity=severity, base_seed=base_seed)
