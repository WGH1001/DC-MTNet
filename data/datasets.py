# -*- coding: utf-8 -*-
"""Unified industrial multi-task Dataset, joint spatial augmentations, and collate_fn."""

from __future__ import annotations

import io
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.mask_to_box import (
    binarize_gray_mask,
    decode_severstal_multiclass_mask,
    derive_cls_label_from_mask,
)
from data.parsers import BaseFileSource, open_file_source, verify_split_integrity

cv2.setNumThreads(0)

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
try:
    import albumentations as A

    HAS_ALBUMENTATIONS = True
except ImportError:  # pragma: no cover
    A = None
    HAS_ALBUMENTATIONS = False

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _clip_and_filter_boxes(
    boxes: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    min_side: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clip Pascal-VOC boxes [x1, y1, x2, y2] to (W, H) and remove degenerate boxes."""
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    out_b = boxes.astype(np.float32).copy()
    out_b[:, [0, 2]] = np.clip(out_b[:, [0, 2]], 0.0, float(width))
    out_b[:, [1, 3]] = np.clip(out_b[:, [1, 3]], 0.0, float(height))
    ws = out_b[:, 2] - out_b[:, 0]
    hs = out_b[:, 3] - out_b[:, 1]
    keep = (ws >= min_side) & (hs >= min_side)
    return out_b[keep], labels[keep].astype(np.int64)


class JointMultiTaskTransform:
    """Synchronized image + mask + bbox transform supporting Albumentations with OpenCV fallback."""

    def __init__(
        self,
        input_size: Tuple[int, int],
        is_train: bool = False,
        use_albumentations: bool = True,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        color_jitter_prob: float = 0.4,
    ) -> None:
        self.target_h, self.target_w = int(input_size[0]), int(input_size[1])
        self.is_train = bool(is_train)
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.color_jitter_prob = color_jitter_prob
        self._albu = None

        if use_albumentations and HAS_ALBUMENTATIONS:
            ops: List[Any] = [A.Resize(height=self.target_h, width=self.target_w)]
            if self.is_train:
                ops.extend(
                    [
                        A.HorizontalFlip(p=self.hflip_prob),
                        A.VerticalFlip(p=self.vflip_prob),
                        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=self.color_jitter_prob),
                    ]
                )
            self._albu = A.Compose(
                ops,
                bbox_params=A.BboxParams(
                    format="pascal_voc",
                    label_fields=["det_labels"],
                    min_visibility=0.2,
                ),
            )

    def set_seed(self, seed: int) -> None:
        """Seed internal Albumentations Compose RNG (when supported) for fork worker isolation."""
        if self._albu is not None and hasattr(self._albu, "set_random_seed"):
            self._albu.set_random_seed(int(seed))

    def __call__(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray],
        boxes: np.ndarray,
        det_labels: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
        h0, w0 = image.shape[:2]
        boxes, det_labels = _clip_and_filter_boxes(boxes, det_labels, width=w0, height=h0, min_side=1.0)

        if self._albu is not None:
            kwargs: Dict[str, Any] = {
                "image": image,
                "bboxes": boxes.tolist(),
                "det_labels": det_labels.tolist(),
            }
            if mask is not None:
                kwargs["mask"] = mask
            res = self._albu(**kwargs)
            out_img = res["image"]
            out_mask = res.get("mask", None)
            raw_boxes = res["bboxes"]
            raw_labels = res["det_labels"]
            out_boxes = (
                np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 4)
                if len(raw_boxes) > 0
                else np.zeros((0, 4), dtype=np.float32)
            )
            out_labels = (
                np.asarray(raw_labels, dtype=np.int64).reshape(-1)
                if len(raw_labels) > 0
                else np.zeros((0,), dtype=np.int64)
            )
            out_boxes, out_labels = _clip_and_filter_boxes(
                out_boxes, out_labels, width=self.target_w, height=self.target_h
            )
            return out_img, out_mask, out_boxes, out_labels

        # Deterministic pure-OpenCV/NumPy joint transform backend
        sx = self.target_w / float(w0)
        sy = self.target_h / float(h0)
        out_img = cv2.resize(image, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
        out_mask = (
            cv2.resize(mask, (self.target_w, self.target_h), interpolation=cv2.INTER_NEAREST)
            if mask is not None
            else None
        )
        out_boxes = boxes.copy()
        if out_boxes.shape[0] > 0:
            out_boxes[:, [0, 2]] *= sx
            out_boxes[:, [1, 3]] *= sy
        out_labels = det_labels.copy()

        if self.is_train:
            if random.random() < self.hflip_prob:
                out_img = np.ascontiguousarray(out_img[:, ::-1, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[:, ::-1])
                if out_boxes.shape[0] > 0:
                    x1 = self.target_w - out_boxes[:, 2]
                    x2 = self.target_w - out_boxes[:, 0]
                    out_boxes[:, 0] = x1
                    out_boxes[:, 2] = x2

            if random.random() < self.vflip_prob:
                out_img = np.ascontiguousarray(out_img[::-1, :, :])
                if out_mask is not None:
                    out_mask = np.ascontiguousarray(out_mask[::-1, :])
                if out_boxes.shape[0] > 0:
                    y1 = self.target_h - out_boxes[:, 3]
                    y2 = self.target_h - out_boxes[:, 1]
                    out_boxes[:, 1] = y1
                    out_boxes[:, 3] = y2

            if random.random() < self.color_jitter_prob:
                alpha = random.uniform(0.85, 1.15)
                beta = random.uniform(-18.0, 18.0)
                out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        out_boxes, out_labels = _clip_and_filter_boxes(
            out_boxes, out_labels, width=self.target_w, height=self.target_h
        )
        return out_img, out_mask, out_boxes, out_labels


def normalize_image_to_tensor(image_rgb_u8: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB (H, W, 3) image to ImageNet-normalized float32 CHW tensor."""
    img_f = image_rgb_u8.astype(np.float32) / 255.0
    img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1)))


class IndustrialMultiTaskDataset(Dataset):
    """Unified Dataset reading pre-generated split JSONs across all 5 industrial defect benchmarks."""

    def __init__(
        self,
        split_json: Union[str, Path],
        data_root: Union[str, Path],
        split: str = "train",
        input_size: Tuple[int, int] = (256, 256),
        tasks: Sequence[str] = ("cls", "seg", "det"),
        is_train: Optional[bool] = None,
        corruption_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
        use_albumentations: bool = True,
    ) -> None:
        super().__init__()
        self.split_json = Path(split_json).resolve()
        self.data_root = Path(data_root).resolve()
        self.split = split
        self.tasks = list(tasks)
        self.is_train = (split == "train") if is_train is None else bool(is_train)
        self.corruption_fn = corruption_fn

        with self.split_json.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        verify_split_integrity(payload)

        self.meta: Dict[str, Any] = payload["meta"]
        self.dataset_name: str = self.meta["dataset_name"]
        self.cls_mode: str = self.meta["cls_mode"]
        self.has_mask: bool = bool(self.meta["has_mask"])
        self.num_cls_classes: int = int(self.meta["num_cls_classes"])
        self.num_seg_classes: int = int(self.meta["num_seg_classes"])
        self.num_det_classes: int = int(self.meta["num_det_classes"])
        self.records: List[Dict[str, Any]] = payload["splits"][split]

        # Resolve effective root prefix (handles unzipped with/without outer wrapper folder, or .zip)
        self._is_zip = self.data_root.is_file() and self.data_root.suffix.lower() == ".zip"
        self._zip_prefix = self.meta.get("inner_prefix", "") if self._is_zip else ""
        if not self._is_zip:
            self._dir_root = self._resolve_unpacked_root(self.data_root, self.meta.get("inner_prefix", ""))
        else:
            self._dir_root = self.data_root
        self._zip_source: Optional[BaseFileSource] = None

        self.transform = JointMultiTaskTransform(
            input_size=input_size,
            is_train=self.is_train,
            use_albumentations=use_albumentations,
        )

    def _resolve_unpacked_root(self, root: Path, inner_prefix: str) -> Path:
        if not self.records:
            return root
        probe_rel = self.records[0]["image_rel_path"]
        if (root / Path(probe_rel)).is_file():
            return root
        if inner_prefix and (root / Path(inner_prefix) / Path(probe_rel)).is_file():
            return root / Path(inner_prefix)
        return root

    def _read_bytes(self, rel_posix: str) -> bytes:
        if self._is_zip:
            # Lazily open per DataLoader worker process
            if self._zip_source is None:
                self._zip_source = open_file_source(self.data_root)
            return self._zip_source.read_bytes(f"{self._zip_prefix}{rel_posix}")
        return (self._dir_root / Path(rel_posix)).read_bytes()

    def _load_mask(self, rec: Dict[str, Any]) -> Optional[np.ndarray]:
        if not self.has_mask:
            return None
        if self.dataset_name == "severstal":
            rles = {int(k): v for k, v in rec.get("rles", {}).items()}
            return decode_severstal_multiclass_mask(rles, height=rec["height"], width=rec["width"])

        mask_rel = rec.get("mask_rel_path")
        if mask_rel is None:
            return None
        raw = np.asarray(Image.open(io.BytesIO(self._read_bytes(mask_rel))).convert("L"), dtype=np.uint8)
        if self.dataset_name == "neu_seg":
            return raw  # Native integer {0, 1, 2, 3}
        thresh = int(self.meta.get("mask_threshold", 128))
        bin_mask = binarize_gray_mask(raw, threshold=thresh)
        if self.dataset_name == "magnetic_tile":
            cls_id = int(rec.get("mask_class_id", rec["cls_label"]))
            return (bin_mask * cls_id).astype(np.uint8)
        return bin_mask  # KolektorSDD2 binary {0, 1}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_rgb = np.asarray(
            Image.open(io.BytesIO(self._read_bytes(rec["image_rel_path"]))).convert("RGB"),
            dtype=np.uint8,
        )
        mask = self._load_mask(rec)

        boxes = (
            np.asarray(rec["boxes"], dtype=np.float32).reshape(-1, 4)
            if rec.get("boxes")
            else np.zeros((0, 4), dtype=np.float32)
        )
        det_labels = (
            np.asarray(rec["det_labels"], dtype=np.int64)
            if rec.get("det_labels")
            else np.zeros((0,), dtype=np.int64)
        )

        img_t, mask_t, boxes_t, labels_t = self.transform(img_rgb, mask, boxes, det_labels)

        # Optional pure-inference Industrial-C degradation (applied before normalization)
        if self.corruption_fn is not None:
            img_t = self.corruption_fn(img_t, idx)

        # Re-sync cls label with transformed mask when mask-bearing dataset undergoes geometric crop
        if self.has_mask and mask_t is not None and self.is_train:
            cls_val = derive_cls_label_from_mask(
                mask_t,
                cls_mode=self.cls_mode,
                num_fg_classes=self.num_det_classes,
                min_area_px=1,
            )
        else:
            cls_val = rec["cls_label"]

        if self.cls_mode == "multilabel":
            cls_tensor = torch.tensor(cls_val, dtype=torch.float32)
        elif self.cls_mode == "binary":
            cls_tensor = torch.tensor([float(cls_val)], dtype=torch.float32)
        else:
            cls_tensor = torch.tensor(int(cls_val), dtype=torch.long)

        item: Dict[str, Any] = {
            "image": normalize_image_to_tensor(img_t),
            "cls_target": cls_tensor,
            "seg_mask": torch.from_numpy(mask_t.astype(np.int64)) if mask_t is not None else None,
            "det_boxes": torch.from_numpy(boxes_t.astype(np.float32)),
            "det_labels": torch.from_numpy(labels_t.astype(np.int64)),
            "meta": {
                "sample_id": rec["sample_id"],
                "image_rel_path": rec["image_rel_path"],
                "orig_hw": (int(rec["height"]), int(rec["width"])),
                "input_hw": (int(img_t.shape[0]), int(img_t.shape[1])),
                "has_mask": self.has_mask,
                "dataset_name": self.dataset_name,
            },
        }
        return item


class SyntheticMultiTaskDataset(Dataset):
    """Zero-I/O synthetic dataset for fast local RTX 3050 Ti / CPU 1-batch Dry-Run tests."""

    def __init__(
        self,
        num_samples: int = 8,
        input_size: Tuple[int, int] = (256, 256),
        cls_mode: str = "multilabel",
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        has_mask: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.h, self.w = int(input_size[0]), int(input_size[1])
        self.cls_mode = cls_mode
        self.num_cls_classes = num_cls_classes
        self.num_seg_classes = num_seg_classes
        self.num_det_classes = num_det_classes
        self.has_mask = has_mask
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = np.random.default_rng(self.seed + idx)
        img = rng.integers(0, 256, size=(self.h, self.w, 3), dtype=np.uint8)

        mask = np.zeros((self.h, self.w), dtype=np.int64) if self.has_mask else None
        num_boxes = int(rng.integers(0, 4))
        boxes: List[List[float]] = []
        det_labels: List[int] = []

        for _ in range(num_boxes):
            bw = int(rng.integers(12, max(16, self.w // 4)))
            bh = int(rng.integers(8, max(12, self.h // 4)))
            x1 = int(rng.integers(0, max(1, self.w - bw)))
            y1 = int(rng.integers(0, max(1, self.h - bh)))
            x2, y2 = x1 + bw, y1 + bh
            lbl = int(rng.integers(0, self.num_det_classes))
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            det_labels.append(lbl)
            if mask is not None:
                mask[y1:y2, x1:x2] = lbl + 1

        if self.cls_mode == "multilabel":
            vec = [0.0] * self.num_cls_classes
            for lbl in det_labels:
                if lbl < self.num_cls_classes:
                    vec[lbl] = 1.0
            cls_tensor = torch.tensor(vec, dtype=torch.float32)
        elif self.cls_mode == "binary":
            cls_tensor = torch.tensor([1.0 if det_labels else 0.0], dtype=torch.float32)
        else:
            val = (det_labels[0] + 1) if (det_labels and self.cls_mode == "multiclass_with_normal") else (
                det_labels[0] if det_labels else 0
            )
            cls_tensor = torch.tensor(int(val % max(1, self.num_cls_classes)), dtype=torch.long)

        return {
            "image": normalize_image_to_tensor(img),
            "cls_target": cls_tensor,
            "seg_mask": torch.from_numpy(mask) if mask is not None else None,
            "det_boxes": (
                torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
                if boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            ),
            "det_labels": (
                torch.tensor(det_labels, dtype=torch.long)
                if det_labels
                else torch.zeros((0,), dtype=torch.long)
            ),
            "meta": {
                "sample_id": f"synth_{idx:04d}",
                "image_rel_path": f"synthetic/synth_{idx:04d}.jpg",
                "orig_hw": (self.h, self.w),
                "input_hw": (self.h, self.w),
                "has_mask": self.has_mask,
                "dataset_name": "synthetic",
            },
        }


def multitask_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-count detection boxes alongside stacked images, cls targets, and seg masks."""
    images = torch.stack([b["image"] for b in batch], dim=0)
    cls_targets = torch.stack([b["cls_target"] for b in batch], dim=0)
    has_seg = all(b["seg_mask"] is not None for b in batch)
    seg_masks = torch.stack([b["seg_mask"] for b in batch], dim=0) if has_seg else None

    return {
        "images": images,
        "cls_targets": cls_targets,
        "seg_masks": seg_masks,
        "det_boxes": [b["det_boxes"] for b in batch],
        "det_labels": [b["det_labels"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }
