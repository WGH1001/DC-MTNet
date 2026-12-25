# -*- coding: utf-8 -*-
"""Deterministic mask-to-box morphological extraction, Severstal RLE decoding, and label sync."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class MorphBoxConfig:
    """Morphological filtering and box merging configuration for mask-derived GT boxes."""

    close_kernel: int = 3
    min_area_px: int = 16
    min_box_side: int = 2
    merge_distance_px: int = 4
    merge_containment_thresh: float = 0.70

    def to_dict(self) -> Dict[str, Union[int, float]]:
        return asdict(self)

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


def binarize_gray_mask(raw_mask: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Convert grayscale/antialiased 0..255 mask (e.g. Magnetic-Tile, KolektorSDD2) to binary {0, 1}."""
    if raw_mask.ndim == 3:
        raw_mask = raw_mask[..., 0]
    return (raw_mask >= threshold).astype(np.uint8)


def rle_decode_severstal(encoded_pixels: str, height: int = 256, width: int = 1600) -> np.ndarray:
    """Decode Severstal 1-indexed column-major (Fortran order) RLE string into (H, W) uint8 {0, 1} mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    text = (encoded_pixels or "").strip()
    if not text:
        return mask.reshape((height, width), order="F")
    tokens = np.fromstring(text, dtype=np.int64, sep=" ")
    if tokens.size % 2 != 0:
        raise ValueError(f"Malformed RLE string with odd token count: {tokens.size}")
    starts = (tokens[0::2] - 1).tolist()  # 1-indexed -> 0-indexed
    ends = (tokens[0::2] - 1 + tokens[1::2]).tolist()
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask.reshape((height, width), order="F")


def decode_severstal_multiclass_mask(
    class_rles: Dict[int, str],
    height: int = 256,
    width: int = 1600,
) -> np.ndarray:
    """Combine Severstal per-class RLEs (class_id in 1..4) into a single (H, W) uint8 mask {0..4}."""
    full_mask = np.zeros((height, width), dtype=np.uint8)
    for class_id in sorted(class_rles.keys()):
        rle = class_rles[class_id]
        if not rle:
            continue
        cls_bin = rle_decode_severstal(rle, height=height, width=width)
        full_mask[cls_bin > 0] = int(class_id)
    return full_mask


def _should_merge(
    box_a: List[float],
    box_b: List[float],
    merge_distance_px: int,
    containment_thresh: float,
) -> bool:
    """Determine whether two same-class boxes should merge by proximity or containment."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Gap distance along X and Y (0 when overlapping or touching)
    gap_x = max(0.0, max(ax1, bx1) - min(ax2, bx2))
    gap_y = max(0.0, max(ay1, by1) - min(ay2, by2))
    if gap_x <= merge_distance_px and gap_y <= merge_distance_px:
        return True

    # Containment ratio for nested boxes (e.g. hollow/ring-like defects)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    if iw > 0.0 and ih > 0.0:
        inter = iw * ih
        area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
        area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
        if inter / min(area_a, area_b) > containment_thresh:
            return True
    return False


def _merge_same_class_boxes(
    boxes: List[List[float]],
    areas: List[int],
    merge_distance_px: int,
    containment_thresh: float,
) -> Tuple[List[List[float]], List[int]]:
    """Iteratively merge proximity/contained boxes of the same class until fixed point."""
    if len(boxes) <= 1:
        return boxes, areas

    cur_boxes = [list(b) for b in boxes]
    cur_areas = list(areas)

    changed = True
    while changed and len(cur_boxes) > 1:
        changed = False
        n = len(cur_boxes)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        for i in range(n):
            for j in range(i + 1, n):
                if _should_merge(cur_boxes[i], cur_boxes[j], merge_distance_px, containment_thresh):
                    union(i, j)
                    changed = True

        if changed:
            groups: Dict[int, List[int]] = {}
            for idx in range(n):
                groups.setdefault(find(idx), []).append(idx)
            new_boxes: List[List[float]] = []
            new_areas: List[int] = []
            for members in groups.values():
                x1 = min(cur_boxes[m][0] for m in members)
                y1 = min(cur_boxes[m][1] for m in members)
                x2 = max(cur_boxes[m][2] for m in members)
                y2 = max(cur_boxes[m][3] for m in members)
                new_boxes.append([x1, y1, x2, y2])
                new_areas.append(sum(cur_areas[m] for m in members))
            cur_boxes, cur_areas = new_boxes, new_areas

    return cur_boxes, cur_areas


def extract_boxes_from_mask(
    mask: np.ndarray,
    num_fg_classes: int,
    cfg: MorphBoxConfig = MorphBoxConfig(),
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Union[int, float]]]]:
    """Extract tight, filtered, merged Pascal-VOC boxes [x1, y1, x2, y2] from a multi-class mask.

    Args:
        mask: (H, W) integer mask where 0 is background and 1..num_fg_classes are foreground classes.
        num_fg_classes: Number of foreground defect classes.
        cfg: Morphological closing, area filtering, and box merging rules.

    Returns:
        boxes: float32 array of shape (N, 4) in [x1, y1, x2, y2] (0 <= x1 < x2 <= W, 0 <= y1 < y2 <= H).
        det_labels: int64 array of shape (N,) with 0-based foreground class IDs (mask_class - 1).
        meta: List of per-box metadata dicts (mask_class_id, det_label, area_px, aspect_ratio).
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask (H, W), got shape {mask.shape}")
    height, width = mask.shape

    kernel = None
    if cfg.close_kernel >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_kernel, cfg.close_kernel))

    all_records: List[Tuple[int, List[float], int]] = []

    for cls_id in range(1, num_fg_classes + 1):
        raw_bin = (mask == cls_id).astype(np.uint8)
        if not np.any(raw_bin):
            continue

        closed = cv2.morphologyEx(raw_bin, cv2.MORPH_CLOSE, kernel) if kernel is not None else raw_bin
        num_cc, comp_map, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

        cls_boxes: List[List[float]] = []
        cls_areas: List[int] = []

        for comp_idx in range(1, num_cc):
            # Closing only adds pixels, so raw_area <= closed_area; fast O(1) reject
            closed_area = int(stats[comp_idx, cv2.CC_STAT_AREA])
            if closed_area < cfg.min_area_px:
                continue

            left = int(stats[comp_idx, cv2.CC_STAT_LEFT])
            top = int(stats[comp_idx, cv2.CC_STAT_TOP])
            bw = int(stats[comp_idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_idx, cv2.CC_STAT_HEIGHT])

            # Slice strictly to the component ROI (avoids full-frame scan on wide 256x1600 masks)
            comp_roi = (comp_map[top : top + bh, left : left + bw] == comp_idx) & (
                raw_bin[top : top + bh, left : left + bw] > 0
            )
            raw_area = int(comp_roi.sum())
            if raw_area < cfg.min_area_px:
                continue

            ys, xs = np.where(comp_roi)
            x1 = left + int(xs.min())
            y1 = top + int(ys.min())
            x2 = left + int(xs.max()) + 1
            y2 = top + int(ys.max()) + 1

            # Expand 1-px hairline cracks symmetrically before enforcing min_box_side
            if (x2 - x1) < cfg.min_box_side:
                x1 = max(0, x1 - 1)
                x2 = min(width, x2 + 1)
            if (y2 - y1) < cfg.min_box_side:
                y1 = max(0, y1 - 1)
                y2 = min(height, y2 + 1)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(x1 + 1, min(x2, width))
            y2 = max(y1 + 1, min(y2, height))

            if (x2 - x1) < cfg.min_box_side or (y2 - y1) < cfg.min_box_side:
                continue

            cls_boxes.append([float(x1), float(y1), float(x2), float(y2)])
            cls_areas.append(raw_area)

        if not cls_boxes:
            continue

        merged_boxes, merged_areas = _merge_same_class_boxes(
            cls_boxes,
            cls_areas,
            merge_distance_px=cfg.merge_distance_px,
            containment_thresh=cfg.merge_containment_thresh,
        )
        for box, area_px in zip(merged_boxes, merged_areas):
            all_records.append((cls_id, box, area_px))

    # Deterministic sort by (mask_class_id, x1, y1, x2, y2)
    all_records.sort(key=lambda r: (r[0], r[1][0], r[1][1], r[1][2], r[1][3]))

    if not all_records:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            [],
        )

    boxes_arr = np.asarray([r[1] for r in all_records], dtype=np.float32)
    labels_arr = np.asarray([r[0] - 1 for r in all_records], dtype=np.int64)
    meta = []
    for cls_id, box, area_px in all_records:
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        meta.append(
            {
                "mask_class_id": int(cls_id),
                "det_label": int(cls_id - 1),
                "area_px": int(area_px),
                "aspect_ratio": round(max(bw / bh, bh / bw), 3),
            }
        )
    return boxes_arr, labels_arr, meta


def derive_cls_label_from_mask(
    mask: np.ndarray,
    cls_mode: str,
    num_fg_classes: int,
    min_area_px: int = 1,
) -> Union[int, List[int]]:
    """Derive image-level classification target strictly consistent with the pixel mask.

    Args:
        mask: (H, W) integer mask with 0=background and 1..num_fg_classes=foreground classes.
        cls_mode: One of 'binary', 'multilabel', 'multiclass_with_normal'.
        num_fg_classes: Number of foreground defect classes.
        min_area_px: Minimum pixel count for a defect class to be considered present.

    Returns:
        - 'binary': 0 (normal) or 1 (defect)
        - 'multilabel': list of length num_fg_classes with {0, 1}
        - 'multiclass_with_normal': 0 (normal) or dominant foreground class id 1..num_fg_classes
    """
    counts = [int((mask == c).sum()) for c in range(1, num_fg_classes + 1)]
    present = [1 if cnt >= min_area_px else 0 for cnt in counts]

    if cls_mode == "binary":
        return 1 if any(present) else 0
    if cls_mode == "multilabel":
        return present
    if cls_mode == "multiclass_with_normal":
        if not any(present):
            return 0
        # Dominant class by foreground pixel area (deterministic tie-break by smaller class id)
        best_idx = max(range(num_fg_classes), key=lambda i: (counts[i], -i))
        return best_idx + 1
    raise ValueError(f"Unsupported cls_mode: {cls_mode}")
