# -*- coding: utf-8 -*-
"""CLI script to generate deterministic, leak-free split JSON files for all 5 datasets.

Works both on unpacked directories (e.g. Featurize /home/featurize/data/NEU-Seg)
and directly read-only on .zip archives (e.g. E:/1awgh/NEU-Seg.zip).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.mask_to_box import MorphBoxConfig
from data.parsers import PARSER_REGISTRY, make_fewshot_train_subset, open_file_source


DEFAULT_MORPH = {
    "neu_seg": MorphBoxConfig(close_kernel=3, min_area_px=16),
    "magnetic_tile": MorphBoxConfig(close_kernel=3, min_area_px=16),
    "kolektor_sdd2": MorphBoxConfig(close_kernel=3, min_area_px=12),
    "severstal": MorphBoxConfig(close_kernel=5, min_area_px=32),
}

DEFAULT_SOURCE_NAMES = {
    "neu_seg": ("NEU-Seg", "NEU-Seg.zip"),
    "magnetic_tile": ("Magnetic-Tile", "Magnetic-Tile.zip"),
    "kolektor_sdd2": ("KolektorSDD2", "KolektorSDD2.zip"),
    "severstal": ("severstal-steel-defect-detection", "severstal-steel-defect-detection.zip"),
    "pku_pcb": ("PKU-Market-PCB", "PKU-Market-PCB.zip"),
}


def _dump_json(payload: dict, out_file: Path, compact: bool) -> None:
    with out_file.open("w", encoding="utf-8") as f:
        if compact:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def build_split(
    dataset: str,
    source_path: Path,
    out_dir: Path,
    seed: int,
    fewshot_ratios: List[float],
    compact: bool = False,
) -> Path:
    if dataset not in PARSER_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset}'. Supported: {list(PARSER_REGISTRY.keys())}")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open_file_source(source_path) as src:
        parser = PARSER_REGISTRY[dataset]
        if dataset in DEFAULT_MORPH:
            payload = parser(src, seed=seed, morph_cfg=DEFAULT_MORPH[dataset])
        else:
            payload = parser(src, seed=seed)

    # Use compact JSON automatically for large Severstal RLE payload
    use_compact = compact or (dataset == "severstal")
    out_file = out_dir / f"{dataset}_seed{seed}.json"
    _dump_json(payload, out_file, compact=use_compact)

    meta = payload["meta"]
    print(
        f"[OK] {dataset:14s} -> {out_file.as_posix()} | "
        f"counts={meta['counts']} | sha256={meta['split_sha256'][:12]}"
    )

    for ratio in fewshot_ratios:
        fs_payload = make_fewshot_train_subset(payload, ratio=ratio, seed=seed)
        pct = int(round(ratio * 100))
        fs_file = out_dir / f"{dataset}_seed{seed}_fewshot{pct}.json"
        _dump_json(fs_payload, fs_file, compact=use_compact)
        print(
            f"     fewshot {pct:2d}%   -> {fs_file.as_posix()} | "
            f"train={fs_payload['meta']['counts']['train']}"
        )
    return out_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate deterministic split JSONs for DC-MTNet datasets.")
    ap.add_argument(
        "--dataset",
        default="all",
        choices=["all"] + list(PARSER_REGISTRY.keys()),
        help="Dataset name or 'all'",
    )
    ap.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Path to single dataset dir/.zip (when --dataset != all), or parent data root (when --dataset all)",
    )
    ap.add_argument("--out-dir", default=REPO_ROOT / "data" / "splits", type=Path, help="Output split directory")
    ap.add_argument("--seed", default=42, type=int, help="Random seed for stratified/board-disjoint splitting")
    ap.add_argument(
        "--fewshot",
        nargs="*",
        type=float,
        default=[],
        help="Optional few-shot train ratios (e.g. --fewshot 0.1 0.25 0.5)",
    )
    ap.add_argument("--compact", action="store_true", help="Write compact JSON without indentation")
    args = ap.parse_args()

    if args.dataset != "all":
        build_split(args.dataset, args.source, args.out_dir, args.seed, args.fewshot, compact=args.compact)
        return

    for ds_name, candidates in DEFAULT_SOURCE_NAMES.items():
        found = None
        for cand in candidates:
            p = args.source / cand
            if p.exists():
                found = p
                break
        if found is None:
            print(f"[SKIP] {ds_name:14s} (not found under {args.source})")
            continue
        build_split(ds_name, found, args.out_dir, args.seed, args.fewshot, compact=args.compact)


if __name__ == "__main__":
    main()
