#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify 100% reachability and split integrity for extracted cloud datasets under --data-root."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.parsers import verify_split_integrity

DATASET_MAP: Dict[str, Tuple[str, str]] = {
    "neu_seg": ("NEU-Seg", "data/splits/neu_seg_seed42.json"),
    "magnetic_tile": ("Magnetic-Tile", "data/splits/magnetic_tile_seed42.json"),
    "kolektor_sdd2": ("KolektorSDD2", "data/splits/kolektor_sdd2_seed42.json"),
    "severstal": ("severstal-steel-defect-detection", "data/splits/severstal_seed42.json"),
    "pku_pcb": ("PKU-Market-PCB", "data/splits/pku_pcb_seed42.json"),
}


def _resolve_file(root: Path, rel_path: str, inner_prefix: str = "") -> bool:
    """Match IndustrialMultiTaskDataset._resolve_unpacked_root() file resolution exactly."""
    if (root / Path(rel_path)).is_file():
        return True
    if inner_prefix and (root / Path(inner_prefix) / Path(rel_path)).is_file():
        return True
    return False


def verify_split_dir(split_path: Path, ds_dir: Path, ds_key: str = "dataset") -> Tuple[bool, str]:
    """Verify split JSON integrity and 100% file reachability (with or without meta['inner_prefix'])."""
    if not split_path.is_file():
        return False, f"[{ds_key}] Split JSON missing: {split_path}"
    if not ds_dir.is_dir():
        return False, f"[{ds_key}] Extracted directory missing: {ds_dir}"

    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    verify_split_integrity(payload)

    inner_prefix = str(payload.get("meta", {}).get("inner_prefix", "") or "")
    missing: List[str] = []
    total_checked = 0
    for sp_name, records in payload["splits"].items():
        for rec in records:
            total_checked += 1
            img_rel = rec["image_rel_path"]
            if not _resolve_file(ds_dir, img_rel, inner_prefix=inner_prefix):
                missing.append(f"{sp_name}:img:{img_rel}")
            mask_rel = rec.get("mask_rel_path")
            if mask_rel:
                if not _resolve_file(ds_dir, mask_rel, inner_prefix=inner_prefix):
                    missing.append(f"{sp_name}:mask:{mask_rel}")
            if len(missing) >= 10:
                break
        if len(missing) >= 10:
            break

    if missing:
        return False, f"[{ds_key}] MISSING files under {ds_dir} (inner_prefix='{inner_prefix}', first {len(missing)}): {missing}"
    counts = {k: len(v) for k, v in payload["splits"].items()}
    return True, f"[{ds_key}] OK ({total_checked} samples verified, splits={counts}, inner_prefix='{inner_prefix}') -> {ds_dir}"


def verify_dataset(ds_key: str, data_root: Path) -> Tuple[bool, str]:
    folder_name, split_rel = DATASET_MAP[ds_key]
    ds_dir = data_root / folder_name
    split_path = REPO_ROOT / split_rel
    return verify_split_dir(split_path=split_path, ds_dir=ds_dir, ds_key=ds_key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify cloud dataset directories against data/splits/*.json.")
    parser.add_argument("--data-root", type=str, default="/home/featurize/data")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASET_MAP.keys()),
        choices=list(DATASET_MAP.keys()),
    )
    parser.add_argument("--strict-all", action="store_true", help="Fail if any requested dataset folder is absent.")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    any_fail = False
    checked_any = False

    for ds_key in args.datasets:
        folder_name, _ = DATASET_MAP[ds_key]
        ds_dir = data_root / folder_name
        if not ds_dir.is_dir() and not args.strict_all:
            print(f"[{ds_key}] SKIP (directory not present: {ds_dir})")
            continue
        checked_any = True
        ok, msg = verify_dataset(ds_key, data_root)
        print(msg)
        if not ok:
            any_fail = True

    if not checked_any:
        print(f"ERROR: No dataset directories found under {data_root}", file=sys.stderr)
        sys.exit(1)
    if any_fail:
        sys.exit(1)
    print("All present datasets passed 100% split integrity and file reachability checks.")


if __name__ == "__main__":
    main()
