# -*- coding: utf-8 -*-
"""Whitelisted raw parsers and deterministic leak-free splitters for all 5 industrial datasets.

Supports both unpacked filesystem directories (Featurize cloud / local disk) and
read-only ZIP archives (for zero-extraction verification and split generation).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from data.mask_to_box import (
    MorphBoxConfig,
    binarize_gray_mask,
    decode_severstal_multiclass_mask,
    derive_cls_label_from_mask,
    extract_boxes_from_mask,
)


# ------------------------------------------------------------------------------
# Read-only Data Source Abstraction (Directory or ZIP archive)
# ------------------------------------------------------------------------------


class BaseFileSource:
    """Uniform read-only POSIX file accessor over a directory or a ZIP file."""

    def list_files(self) -> List[str]:
        raise NotImplementedError

    def read_bytes(self, rel_posix_path: str) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self) -> "BaseFileSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class DirFileSource(BaseFileSource):
    """Read-only accessor over an unpacked local/cloud directory."""

    def __init__(self, root: Union[str, Path]) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.root}")

    def list_files(self) -> List[str]:
        rels = [p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()]
        rels.sort()
        return rels

    def read_bytes(self, rel_posix_path: str) -> bytes:
        return (self.root / Path(rel_posix_path)).read_bytes()


class ZipFileSource(BaseFileSource):
    """Read-only accessor over a ZIP archive without extracting to disk."""

    def __init__(self, zip_path: Union[str, Path]) -> None:
        self.zip_path = Path(zip_path).resolve()
        if not self.zip_path.is_file():
            raise FileNotFoundError(f"ZIP archive not found: {self.zip_path}")
        self._zf = zipfile.ZipFile(self.zip_path, "r")

    def list_files(self) -> List[str]:
        names = [info.filename for info in self._zf.infolist() if not info.is_dir()]
        names.sort()
        return names

    def read_bytes(self, rel_posix_path: str) -> bytes:
        return self._zf.read(rel_posix_path)

    def close(self) -> None:
        self._zf.close()


def open_file_source(path_like: Union[str, Path]) -> BaseFileSource:
    """Open either an unpacked directory or a .zip archive read-only."""
    p = Path(path_like)
    if p.is_file() and p.suffix.lower() == ".zip":
        return ZipFileSource(p)
    return DirFileSource(p)


def _strip_prefix(path_str: str, prefix: str) -> str:
    if prefix and path_str.startswith(prefix):
        return path_str[len(prefix) :]
    return path_str


def _detect_inner_prefix(files: Sequence[str], marker_subpaths: Sequence[str]) -> str:
    """Detect optional outer wrapper folder (e.g. 'NEU_Seg-main/') from sorted POSIX file list."""
    for f in files:
        for marker in marker_subpaths:
            if f == marker or f.startswith(marker):
                return ""
            idx = f.find("/" + marker)
            if idx != -1:
                return f[: idx + 1]
    raise RuntimeError(f"Could not locate expected dataset markers {marker_subpaths} in source.")


def _read_gray_png(source: BaseFileSource, full_key: str) -> np.ndarray:
    im = Image.open(io.BytesIO(source.read_bytes(full_key))).convert("L")
    return np.asarray(im, dtype=np.uint8)


def _read_image_hw(source: BaseFileSource, full_key: str) -> Tuple[int, int]:
    with Image.open(io.BytesIO(source.read_bytes(full_key))) as im:
        w, h = im.size
    return int(h), int(w)


# ------------------------------------------------------------------------------
# Stratified / Board-Disjoint Splitting Helpers
# ------------------------------------------------------------------------------


def _safe_stratify_keys(raw_keys: Sequence[Any], min_count: int = 3) -> List[str]:
    """Fold singleton/rare multi-label combos into their rarest constituent class so stratification never fails."""
    key_counts = Counter(raw_keys)
    # Count single-label frequencies for tuple keys
    elem_counts: Counter = Counter()
    for k in raw_keys:
        if isinstance(k, tuple):
            for el in k:
                elem_counts[el] += 1

    safe: List[str] = []
    for k in raw_keys:
        if key_counts[k] >= min_count:
            safe.append(str(k))
        elif isinstance(k, tuple) and len(k) > 0:
            rarest = min(k, key=lambda el: (elem_counts[el], el))
            safe.append(f"rare_{rarest}")
        else:
            safe.append("rare_other")

    # Second pass: if any folded bucket still has < min_count, merge into 'rare_fallback'
    final_counts = Counter(safe)
    return [s if final_counts[s] >= min_count else "rare_fallback" for s in safe]


def stratified_two_way_split(
    records: List[Dict[str, Any]],
    strat_keys: Sequence[Any],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic two-way stratified split (train / val) on pre-sorted records."""
    safe_keys = _safe_stratify_keys(strat_keys, min_count=2)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    idx = np.arange(len(records))
    tr_idx, va_idx = next(splitter.split(idx, safe_keys))
    train_recs = [records[i] for i in sorted(tr_idx.tolist())]
    val_recs = [records[i] for i in sorted(va_idx.tolist())]
    return train_recs, val_recs


def stratified_three_way_split(
    records: List[Dict[str, Any]],
    strat_keys: Sequence[Any],
    ratios: Tuple[float, float, float],
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic three-way stratified split (train / val / test) on pre-sorted records."""
    r_tr, r_va, r_te = ratios
    if not np.isclose(r_tr + r_va + r_te, 1.0, atol=1e-4):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    safe_keys = _safe_stratify_keys(strat_keys, min_count=3)
    idx = np.arange(len(records))

    # First split off test
    s1 = StratifiedShuffleSplit(n_splits=1, test_size=r_te, random_state=seed)
    trva_idx, te_idx = next(s1.split(idx, safe_keys))

    # Then split train vs val from remaining
    va_rel_ratio = r_va / (r_tr + r_va)
    trva_keys = _safe_stratify_keys([strat_keys[i] for i in trva_idx], min_count=2)
    s2 = StratifiedShuffleSplit(n_splits=1, test_size=va_rel_ratio, random_state=seed + 1)
    tr_sub, va_sub = next(s2.split(trva_idx, trva_keys))

    tr_idx = trva_idx[tr_sub]
    va_idx = trva_idx[va_sub]

    return (
        [records[i] for i in sorted(tr_idx.tolist())],
        [records[i] for i in sorted(va_idx.tolist())],
        [records[i] for i in sorted(te_idx.tolist())],
    )


def board_disjoint_split(
    records: List[Dict[str, Any]],
    seed: int,
    num_val_boards: int = 2,
    num_test_boards: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[str]]]:
    """Deterministic Board-Disjoint split over PCB template board IDs with balanced sample count."""
    board_counts = Counter(r["board_id"] for r in records)
    boards = sorted(board_counts.keys())
    if len(boards) <= num_val_boards + num_test_boards:
        raise ValueError(f"Not enough boards ({len(boards)}) for val={num_val_boards}, test={num_test_boards}")

    rng = random.Random(seed)
    total = len(records)
    target_val = total * (num_val_boards / len(boards))
    target_test = total * (num_test_boards / len(boards))

    # Sample deterministic seeded permutations and pick the most count-balanced assignment
    best_perm = None
    best_cost = float("inf")
    for _ in range(256):
        perm = list(boards)
        rng.shuffle(perm)
        te_b = perm[:num_test_boards]
        va_b = perm[num_test_boards : num_test_boards + num_val_boards]
        te_n = sum(board_counts[b] for b in te_b)
        va_n = sum(board_counts[b] for b in va_b)
        cost = abs(te_n - target_test) + abs(va_n - target_val)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    assert best_perm is not None
    test_boards = sorted(best_perm[:num_test_boards])
    val_boards = sorted(best_perm[num_test_boards : num_test_boards + num_val_boards])
    train_boards = sorted(best_perm[num_test_boards + num_val_boards :])

    tb_set, vb_set, trb_set = set(test_boards), set(val_boards), set(train_boards)
    assert trb_set.isdisjoint(vb_set) and trb_set.isdisjoint(tb_set) and vb_set.isdisjoint(tb_set)

    tr_recs = [r for r in records if r["board_id"] in trb_set]
    va_recs = [r for r in records if r["board_id"] in vb_set]
    te_recs = [r for r in records if r["board_id"] in tb_set]
    board_map = {"train": train_boards, "val": val_boards, "test": test_boards}
    return tr_recs, va_recs, te_recs, board_map


# ------------------------------------------------------------------------------
# Dataset-Specific Whitelisted Parsers
# ------------------------------------------------------------------------------


def parse_neu_seg(
    source: BaseFileSource,
    seed: int = 42,
    val_ratio: float = 0.15,
    morph_cfg: MorphBoxConfig = MorphBoxConfig(close_kernel=3, min_area_px=16),
) -> Dict[str, Any]:
    """Parse NEU-Seg: whitelist images/{training,test} and annotations/{training,test} only."""
    all_files = source.list_files()
    prefix = _detect_inner_prefix(all_files, ["images/training/", "annotations/training/"])

    def collect_official(sub_split: str) -> List[Dict[str, Any]]:
        img_prefix = f"{prefix}images/{sub_split}/"
        ann_prefix = f"{prefix}annotations/{sub_split}/"
        img_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(img_prefix) and Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        ann_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(ann_prefix) and Path(f).suffix.lower() == ".png"
        }
        stems = sorted(set(img_map.keys()) & set(ann_map.keys()))
        if not stems:
            raise RuntimeError(f"No matched NEU-Seg pairs found under {img_prefix}")

        recs: List[Dict[str, Any]] = []
        for stem in stems:
            img_full = img_map[stem]
            ann_full = ann_map[stem]
            mask = _read_gray_png(source, ann_full)
            h, w = mask.shape
            boxes, det_labels, _ = extract_boxes_from_mask(mask, num_fg_classes=3, cfg=morph_cfg)
            cls_vec = derive_cls_label_from_mask(mask, cls_mode="multilabel", num_fg_classes=3, min_area_px=1)
            recs.append(
                {
                    "sample_id": f"{sub_split}_{stem}",
                    "image_rel_path": _strip_prefix(img_full, prefix),
                    "mask_rel_path": _strip_prefix(ann_full, prefix),
                    "height": int(h),
                    "width": int(w),
                    "cls_label": cls_vec,
                    "boxes": boxes.tolist(),
                    "det_labels": det_labels.tolist(),
                }
            )
        recs.sort(key=lambda r: r["image_rel_path"])
        return recs

    train_all = collect_official("training")
    test_recs = collect_official("test")
    strat_keys = [tuple(r["cls_label"]) for r in train_all]
    train_recs, val_recs = stratified_two_way_split(train_all, strat_keys, val_ratio=val_ratio, seed=seed)

    return _finalize_split_payload(
        dataset_name="neu_seg",
        inner_prefix=prefix,
        seed=seed,
        cls_mode="multilabel",
        has_mask=True,
        num_cls_classes=3,
        num_seg_classes=4,
        num_det_classes=3,
        class_names=["inclusion", "patches", "scratches"],
        morph_cfg=morph_cfg,
        splits={"train": train_recs, "val": val_recs, "test": test_recs},
        extra_meta={"official_test_preserved": True, "val_ratio_from_train": val_ratio},
    )


def parse_magnetic_tile(
    source: BaseFileSource,
    seed: int = 42,
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    mask_threshold: int = 128,
    drop_empty_defect_masks: bool = True,
    morph_cfg: MorphBoxConfig = MorphBoxConfig(close_kernel=3, min_area_px=16),
) -> Dict[str, Any]:
    """Parse Magnetic-Tile: strictly whitelist MT_*/Imgs/ only; ignore root README & dataset.jpg/png."""
    all_files = source.list_files()
    prefix = _detect_inner_prefix(all_files, ["MT_Blowhole/Imgs/", "MT_Free/Imgs/"])

    folder_to_cls = {
        "MT_Free": 0,
        "MT_Blowhole": 1,
        "MT_Break": 2,
        "MT_Crack": 3,
        "MT_Fray": 4,
        "MT_Uneven": 5,
    }

    records: List[Dict[str, Any]] = []
    dropped_empty: List[str] = []

    for folder, cls_id in sorted(folder_to_cls.items(), key=lambda kv: kv[1]):
        dir_prefix = f"{prefix}{folder}/Imgs/"
        jpg_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(dir_prefix) and Path(f).suffix.lower() == ".jpg"
        }
        png_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(dir_prefix) and Path(f).suffix.lower() == ".png"
        }
        stems = sorted(set(jpg_map.keys()) & set(png_map.keys()))
        for stem in stems:
            img_full = jpg_map[stem]
            mask_full = png_map[stem]
            raw_mask = _read_gray_png(source, mask_full)
            h, w = raw_mask.shape
            bin_mask = binarize_gray_mask(raw_mask, threshold=mask_threshold)
            if cls_id > 0 and not np.any(bin_mask):
                if drop_empty_defect_masks:
                    dropped_empty.append(_strip_prefix(img_full, prefix))
                    continue
            sem_mask = (bin_mask * cls_id).astype(np.uint8)
            boxes, det_labels, _ = extract_boxes_from_mask(sem_mask, num_fg_classes=5, cfg=morph_cfg)
            records.append(
                {
                    "sample_id": f"{folder}_{stem}",
                    "image_rel_path": _strip_prefix(img_full, prefix),
                    "mask_rel_path": _strip_prefix(mask_full, prefix),
                    "height": int(h),
                    "width": int(w),
                    "cls_label": int(cls_id),
                    "mask_class_id": int(cls_id),
                    "boxes": boxes.tolist(),
                    "det_labels": det_labels.tolist(),
                }
            )

    records.sort(key=lambda r: r["image_rel_path"])
    strat_keys = [r["cls_label"] for r in records]
    train_recs, val_recs, test_recs = stratified_three_way_split(records, strat_keys, ratios=split_ratios, seed=seed)

    return _finalize_split_payload(
        dataset_name="magnetic_tile",
        inner_prefix=prefix,
        seed=seed,
        cls_mode="multiclass_with_normal",
        has_mask=True,
        num_cls_classes=6,
        num_seg_classes=6,
        num_det_classes=5,
        class_names=["Free", "Blowhole", "Break", "Crack", "Fray", "Uneven"],
        morph_cfg=morph_cfg,
        splits={"train": train_recs, "val": val_recs, "test": test_recs},
        extra_meta={
            "mask_threshold": mask_threshold,
            "drop_empty_defect_masks": drop_empty_defect_masks,
            "dropped_empty_defect_samples": dropped_empty,
            "split_ratios": list(split_ratios),
        },
    )


def parse_kolektor_sdd2(
    source: BaseFileSource,
    seed: int = 42,
    val_ratio: float = 0.15,
    mask_threshold: int = 128,
    morph_cfg: MorphBoxConfig = MorphBoxConfig(close_kernel=3, min_area_px=12),
) -> Dict[str, Any]:
    """Parse KolektorSDD2: strictly whitelist <split>/<digits>.png + <digits>_GT.png (reject copy files)."""
    all_files = source.list_files()
    prefix = _detect_inner_prefix(all_files, ["train/", "test/"])
    digit_re = re.compile(r"^\d+$")

    def collect_official(sub_split: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        sp_prefix = f"{prefix}{sub_split}/"
        img_map: Dict[str, str] = {}
        gt_map: Dict[str, str] = {}
        ignored: List[str] = []

        for f in all_files:
            if not f.startswith(sp_prefix):
                continue
            rel_name = f[len(sp_prefix) :]
            if "/" in rel_name or not rel_name.lower().endswith(".png"):
                ignored.append(_strip_prefix(f, prefix))
                continue
            stem = rel_name[:-4]
            if stem.endswith("_GT"):
                base = stem[:-3]
                if digit_re.match(base):
                    gt_map[base] = f
                else:
                    ignored.append(_strip_prefix(f, prefix))
            elif digit_re.match(stem):
                img_map[stem] = f
            else:
                ignored.append(_strip_prefix(f, prefix))

        stems = sorted(set(img_map.keys()) & set(gt_map.keys()))
        recs: List[Dict[str, Any]] = []
        for stem in stems:
            img_full = img_map[stem]
            gt_full = gt_map[stem]
            raw_mask = _read_gray_png(source, gt_full)
            h, w = raw_mask.shape
            bin_mask = binarize_gray_mask(raw_mask, threshold=mask_threshold)
            cls_label = 1 if np.any(bin_mask) else 0
            boxes, det_labels, _ = extract_boxes_from_mask(bin_mask, num_fg_classes=1, cfg=morph_cfg)
            recs.append(
                {
                    "sample_id": f"{sub_split}_{stem}",
                    "image_rel_path": _strip_prefix(img_full, prefix),
                    "mask_rel_path": _strip_prefix(gt_full, prefix),
                    "height": int(h),
                    "width": int(w),
                    "cls_label": int(cls_label),
                    "boxes": boxes.tolist(),
                    "det_labels": det_labels.tolist(),
                }
            )
        recs.sort(key=lambda r: r["image_rel_path"])
        return recs, ignored

    train_all, ign_tr = collect_official("train")
    test_recs, ign_te = collect_official("test")
    strat_keys = [r["cls_label"] for r in train_all]
    train_recs, val_recs = stratified_two_way_split(train_all, strat_keys, val_ratio=val_ratio, seed=seed)

    return _finalize_split_payload(
        dataset_name="kolektor_sdd2",
        inner_prefix=prefix,
        seed=seed,
        cls_mode="binary",
        has_mask=True,
        num_cls_classes=1,
        num_seg_classes=1,
        num_det_classes=1,
        class_names=["defect"],
        morph_cfg=morph_cfg,
        splits={"train": train_recs, "val": val_recs, "test": test_recs},
        extra_meta={
            "official_test_preserved": True,
            "val_ratio_from_train": val_ratio,
            "mask_threshold": mask_threshold,
            "ignored_non_canonical_files": sorted(ign_tr + ign_te),
        },
    )


def parse_severstal(
    source: BaseFileSource,
    seed: int = 42,
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    morph_cfg: MorphBoxConfig = MorphBoxConfig(close_kernel=5, min_area_px=32),
) -> Dict[str, Any]:
    """Parse Severstal Steel: whitelist train_images/*.jpg + train.csv (including 5,902 defect-free images)."""
    all_files = source.list_files()
    prefix = _detect_inner_prefix(all_files, ["train.csv", "train_images/"])

    csv_full = f"{prefix}train.csv"
    img_prefix = f"{prefix}train_images/"
    train_imgs = sorted(
        f for f in all_files if f.startswith(img_prefix) and Path(f).suffix.lower() == ".jpg"
    )
    if not train_imgs:
        raise RuntimeError(f"No training images found under {img_prefix}")

    raw_csv = source.read_bytes(csv_full).decode("utf-8-sig")
    rles_by_img: Dict[str, Dict[int, str]] = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw_csv)):
        if "ImageId_ClassId" in row:
            img_id, cls_s = row["ImageId_ClassId"].rsplit("_", 1)
            enc = (row.get("EncodedPixels") or "").strip()
        else:
            img_id = row["ImageId"].strip()
            cls_s = row["ClassId"].strip()
            enc = (row.get("EncodedPixels") or "").strip()
        if enc:
            rles_by_img[img_id][int(cls_s)] = enc

    height, width = 256, 1600
    records: List[Dict[str, Any]] = []
    clean_count = 0

    for img_full in train_imgs:
        img_id = Path(img_full).name
        cls_rles = rles_by_img.get(img_id, {})
        if not cls_rles:
            clean_count += 1
            cls_vec = [0, 0, 0, 0]
            boxes_list: List[List[float]] = []
            labels_list: List[int] = []
        else:
            mask = decode_severstal_multiclass_mask(cls_rles, height=height, width=width)
            boxes, det_labels, _ = extract_boxes_from_mask(mask, num_fg_classes=4, cfg=morph_cfg)
            cls_vec = derive_cls_label_from_mask(mask, cls_mode="multilabel", num_fg_classes=4, min_area_px=1)
            boxes_list = boxes.tolist()
            labels_list = det_labels.tolist()

        records.append(
            {
                "sample_id": Path(img_id).stem,
                "image_rel_path": _strip_prefix(img_full, prefix),
                "mask_rel_path": None,
                "rles": {str(k): v for k, v in sorted(cls_rles.items())},
                "height": height,
                "width": width,
                "cls_label": cls_vec,
                "boxes": boxes_list,
                "det_labels": labels_list,
            }
        )

    records.sort(key=lambda r: r["image_rel_path"])
    strat_keys = [tuple(r["cls_label"]) for r in records]
    train_recs, val_recs, test_recs = stratified_three_way_split(records, strat_keys, ratios=split_ratios, seed=seed)

    return _finalize_split_payload(
        dataset_name="severstal",
        inner_prefix=prefix,
        seed=seed,
        cls_mode="multilabel",
        has_mask=True,
        num_cls_classes=4,
        num_seg_classes=5,
        num_det_classes=4,
        class_names=["class_1", "class_2", "class_3", "class_4"],
        morph_cfg=morph_cfg,
        splits={"train": train_recs, "val": val_recs, "test": test_recs},
        extra_meta={
            "total_train_images": len(train_imgs),
            "defect_free_images": clean_count,
            "defect_images": len(train_imgs) - clean_count,
            "split_ratios": list(split_ratios),
        },
    )


def parse_pku_pcb(
    source: BaseFileSource,
    seed: int = 42,
    num_val_boards: int = 2,
    num_test_boards: int = 2,
) -> Dict[str, Any]:
    """Parse PKU-Market-PCB: strictly whitelist upright images/ + Annotations/ (693 pairs), Board-Disjoint split."""
    all_files = source.list_files()
    prefix = _detect_inner_prefix(all_files, ["images/Missing_hole/", "Annotations/Missing_hole/"])

    class_names = [
        "missing_hole",
        "mouse_bite",
        "open_circuit",
        "short",
        "spur",
        "spurious_copper",
    ]
    folder_whitelist = {
        "Missing_hole": 0,
        "Mouse_bite": 1,
        "Open_circuit": 2,
        "Short": 3,
        "Spur": 4,
        "Spurious_copper": 5,
    }
    name_to_idx = {n: i for i, n in enumerate(class_names)}

    records: List[Dict[str, Any]] = []
    for folder, cls_idx in sorted(folder_whitelist.items(), key=lambda kv: kv[1]):
        img_dir = f"{prefix}images/{folder}/"
        ann_dir = f"{prefix}Annotations/{folder}/"
        img_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(img_dir) and Path(f).suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        xml_map = {
            Path(f).stem: f
            for f in all_files
            if f.startswith(ann_dir) and Path(f).suffix.lower() == ".xml"
        }
        stems = sorted(set(img_map.keys()) & set(xml_map.keys()))
        for stem in stems:
            img_full = img_map[stem]
            xml_full = xml_map[stem]
            board_id = stem.split("_")[0]

            root = ET.fromstring(source.read_bytes(xml_full))
            sz_node = root.find("size")
            if sz_node is not None and sz_node.find("width") is not None and sz_node.find("height") is not None:
                w = int(float(sz_node.find("width").text))
                h = int(float(sz_node.find("height").text))
            else:
                h, w = _read_image_hw(source, img_full)

            boxes: List[List[float]] = []
            det_labels: List[int] = []
            for obj in root.findall("object"):
                name = obj.find("name").text.strip().lower()
                if name not in name_to_idx:
                    continue
                bb = obj.find("bndbox")
                x1 = max(0.0, min(float(bb.find("xmin").text), float(w - 1)))
                y1 = max(0.0, min(float(bb.find("ymin").text), float(h - 1)))
                x2 = max(x1 + 1.0, min(float(bb.find("xmax").text), float(w)))
                y2 = max(y1 + 1.0, min(float(bb.find("ymax").text), float(h)))
                boxes.append([x1, y1, x2, y2])
                det_labels.append(name_to_idx[name])

            # Deterministic sort of boxes
            order = sorted(range(len(boxes)), key=lambda i: (det_labels[i], boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3]))
            boxes = [boxes[i] for i in order]
            det_labels = [det_labels[i] for i in order]

            records.append(
                {
                    "sample_id": stem,
                    "board_id": board_id,
                    "image_rel_path": _strip_prefix(img_full, prefix),
                    "annotation_rel_path": _strip_prefix(xml_full, prefix),
                    "mask_rel_path": None,
                    "height": int(h),
                    "width": int(w),
                    "cls_label": int(cls_idx),
                    "boxes": boxes,
                    "det_labels": det_labels,
                }
            )

    records.sort(key=lambda r: r["image_rel_path"])
    train_recs, val_recs, test_recs, board_map = board_disjoint_split(
        records,
        seed=seed,
        num_val_boards=num_val_boards,
        num_test_boards=num_test_boards,
    )

    return _finalize_split_payload(
        dataset_name="pku_pcb",
        inner_prefix=prefix,
        seed=seed,
        cls_mode="multiclass",
        has_mask=False,
        num_cls_classes=6,
        num_seg_classes=0,
        num_det_classes=6,
        class_names=class_names,
        morph_cfg=None,
        splits={"train": train_recs, "val": val_recs, "test": test_recs},
        extra_meta={"split_strategy": "board_disjoint", "boards": board_map},
    )


# ------------------------------------------------------------------------------
# Split Verification, Checksum & Few-Shot Subsetting
# ------------------------------------------------------------------------------


def verify_split_integrity(payload: Dict[str, Any]) -> None:
    """Assert zero image overlap across train/val/test and board-disjointness if applicable."""
    splits = payload["splits"]
    tr_paths = {r["image_rel_path"] for r in splits["train"]}
    va_paths = {r["image_rel_path"] for r in splits["val"]}
    te_paths = {r["image_rel_path"] for r in splits["test"]}

    if not tr_paths.isdisjoint(va_paths):
        raise AssertionError(f"Data leakage between train and val: {len(tr_paths & va_paths)} images")
    if not tr_paths.isdisjoint(te_paths):
        raise AssertionError(f"Data leakage between train and test: {len(tr_paths & te_paths)} images")
    if not va_paths.isdisjoint(te_paths):
        raise AssertionError(f"Data leakage between val and test: {len(va_paths & te_paths)} images")

    if payload["meta"].get("split_strategy") == "board_disjoint":
        tr_b = {r["board_id"] for r in splits["train"]}
        va_b = {r["board_id"] for r in splits["val"]}
        te_b = {r["board_id"] for r in splits["test"]}
        if not (tr_b.isdisjoint(va_b) and tr_b.isdisjoint(te_b) and va_b.isdisjoint(te_b)):
            raise AssertionError(f"Board leakage detected: train={tr_b}, val={va_b}, test={te_b}")


def _finalize_split_payload(
    dataset_name: str,
    inner_prefix: str,
    seed: int,
    cls_mode: str,
    has_mask: bool,
    num_cls_classes: int,
    num_seg_classes: int,
    num_det_classes: int,
    class_names: List[str],
    morph_cfg: Optional[MorphBoxConfig],
    splits: Dict[str, List[Dict[str, Any]]],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # Compute deterministic SHA-256 checksum over the ordered split paths
    sig_obj = {k: [r["image_rel_path"] for r in v] for k, v in sorted(splits.items())}
    checksum = hashlib.sha256(json.dumps(sig_obj, sort_keys=True).encode("utf-8")).hexdigest()

    meta: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "inner_prefix": inner_prefix,
        "split_seed": int(seed),
        "cls_mode": cls_mode,
        "has_mask": bool(has_mask),
        "num_cls_classes": int(num_cls_classes),
        "num_seg_classes": int(num_seg_classes),
        "num_det_classes": int(num_det_classes),
        "class_names": list(class_names),
        "morph_config": morph_cfg.to_dict() if morph_cfg is not None else None,
        "morph_config_hash": morph_cfg.config_hash() if morph_cfg is not None else None,
        "counts": {k: len(v) for k, v in splits.items()},
        "split_sha256": checksum,
    }
    if extra_meta:
        meta.update(extra_meta)

    payload = {"meta": meta, "splits": splits}
    verify_split_integrity(payload)
    return payload


def make_fewshot_train_subset(
    payload: Dict[str, Any],
    ratio: float,
    seed: int = 42,
) -> Dict[str, Any]:
    """Create a deterministic stratified few-shot subset (e.g. 0.10, 0.25, 0.50) of the train split."""
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"Few-shot ratio must be in (0, 1), got {ratio}")

    train_recs = list(payload["splits"]["train"])
    cls_mode = payload["meta"]["cls_mode"]
    strat_keys = [
        tuple(r["cls_label"]) if cls_mode == "multilabel" else r["cls_label"]
        for r in train_recs
    ]
    safe_keys = _safe_stratify_keys(strat_keys, min_count=2)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=ratio, random_state=seed)
    sub_idx, _ = next(splitter.split(np.arange(len(train_recs)), safe_keys))
    sub_train = [train_recs[i] for i in sorted(sub_idx.tolist())]

    new_payload = json.loads(json.dumps(payload))
    new_payload["splits"]["train"] = sub_train
    new_payload["meta"]["fewshot_ratio"] = float(ratio)
    new_payload["meta"]["fewshot_seed"] = int(seed)
    new_payload["meta"]["counts"]["train"] = len(sub_train)
    sig_obj = {k: [r["image_rel_path"] for r in v] for k, v in sorted(new_payload["splits"].items())}
    new_payload["meta"]["split_sha256"] = hashlib.sha256(
        json.dumps(sig_obj, sort_keys=True).encode("utf-8")
    ).hexdigest()
    verify_split_integrity(new_payload)
    return new_payload


PARSER_REGISTRY = {
    "neu_seg": parse_neu_seg,
    "magnetic_tile": parse_magnetic_tile,
    "kolektor_sdd2": parse_kolektor_sdd2,
    "severstal": parse_severstal,
    "pku_pcb": parse_pku_pcb,
}
