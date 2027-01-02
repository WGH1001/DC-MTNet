#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC-MTNet unified training CLI (supports YAML _base_, --override, --resume, --init-from, --dry-run)."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader

if "file_system" in mp.get_all_sharing_strategies():
    mp.set_sharing_strategy("file_system")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.datasets import IndustrialMultiTaskDataset, SyntheticMultiTaskDataset, multitask_collate_fn
from engine.evaluator import build_evaluator
from engine.trainer import Trainer
from losses.multitask_loss import build_loss_bundle
from models.baselines.mtl_architectures import build_mtl_model
from optim.grad_rectifier import build_grad_rectifier
from optim.task_weighting import build_task_weighter
from utils.config import deep_merge, load_config, resolve_path
from utils.seed import make_generator, seed_everything, seed_worker


def resolve_seed(cfg: Dict[str, Any]) -> int:
    """Resolve training seed honoring train.seed over experiment.seed and synchronize both keys."""
    train_cfg = cfg.setdefault("train", {})
    exp_cfg = cfg.setdefault("experiment", {})
    if "seed" in train_cfg and train_cfg["seed"] is not None:
        seed = int(train_cfg["seed"])
    elif "seed" in exp_cfg and exp_cfg["seed"] is not None:
        seed = int(exp_cfg["seed"])
    else:
        seed = 42
    train_cfg["seed"] = seed
    exp_cfg["seed"] = seed
    return seed


def resolve_device(device_arg: str = "auto") -> torch.device:
    key = device_arg.strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(key)


def resolve_output_dir(cfg: Dict[str, Any], explicit_out: Optional[str], seed: int) -> Path:
    if explicit_out:
        return Path(explicit_out).resolve()
    exp_cfg = cfg.get("experiment", {})
    if exp_cfg.get("output_dir"):
        base = resolve_path(exp_cfg["output_dir"], base_dir=REPO_ROOT)
        return base if base.name == f"seed_{seed}" else (base / f"seed_{seed}")
    exp_name = str(exp_cfg.get("name", "unnamed_exp"))
    return (REPO_ROOT / "outputs" / exp_name / f"seed_{seed}").resolve()


def load_pretrained_transfer_weights(
    model: nn.Module,
    checkpoint_path: Path,
    skip_heads: bool = False,
) -> Dict[str, Any]:
    """Load shape-compatible backbone/adapter weights from a source checkpoint (e.g., Severstal -> NEU-Seg).

    Automatically skips task heads or layers whose tensor shapes do not match the target dataset
    (e.g., 4-class Severstal heads -> 3-class NEU-Seg heads) and prints a concise layer summary.
    """
    ckpt_p = Path(checkpoint_path).resolve()
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Transfer checkpoint not found: {ckpt_p}")

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt)
    dst_state = model.state_dict()

    filtered: Dict[str, torch.Tensor] = {}
    matched: List[str] = []
    skipped_shape: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = []
    skipped_heads: List[str] = []
    missing_in_ckpt: List[str] = []

    for k, dst_tensor in dst_state.items():
        if skip_heads and k.startswith("heads."):
            skipped_heads.append(k)
            continue
        if k not in src_state:
            missing_in_ckpt.append(k)
            continue
        src_tensor = src_state[k]
        if tuple(src_tensor.shape) != tuple(dst_tensor.shape):
            skipped_shape.append((k, tuple(src_tensor.shape), tuple(dst_tensor.shape)))
            continue
        filtered[k] = src_tensor
        matched.append(k)

    model.load_state_dict(filtered, strict=False)

    summary = {
        "source_checkpoint": str(ckpt_p),
        "matched_count": len(matched),
        "skipped_shape_count": len(skipped_shape),
        "skipped_heads_count": len(skipped_heads),
        "missing_in_ckpt_count": len(missing_in_ckpt),
        "skipped_shape_keys": [x[0] for x in skipped_shape],
        "skipped_heads_keys": skipped_heads,
        "missing_in_ckpt_keys": missing_in_ckpt,
    }
    print(
        f"[init-from] Loaded {len(matched)}/{len(dst_state)} tensors from {ckpt_p.name} | "
        f"skipped_shape={len(skipped_shape)}, skipped_heads={len(skipped_heads)}, "
        f"missing={len(missing_in_ckpt)}"
    )
    if skipped_shape:
        preview = ", ".join(f"{k}{s1}->{s2}" for k, s1, s2 in skipped_shape[:6])
        print(f"[init-from] Shape-mismatched layers skipped: {preview}")
    return summary


def build_dataloaders(
    cfg: Dict[str, Any],
    tasks: Sequence[str],
    seed: int,
    dry_run: bool = False,
    dry_run_size: int = 128,
    num_workers_override: Optional[int] = None,
    splits: Sequence[str] = ("train", "val", "test"),
) -> Dict[str, DataLoader]:
    """Construct train/val/test DataLoaders (or synthetic zero-I/O loaders under --dry-run)."""
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})

    batch_size = int(train_cfg.get("batch_size", 8))
    if dry_run:
        batch_size = min(batch_size, 2)
        input_size = (int(dry_run_size), int(dry_run_size))
        num_workers = 0
    else:
        raw_sz = data_cfg.get("input_size", [256, 256])
        input_size = (int(raw_sz[0]), int(raw_sz[1]))
        default_nw = 0 if os.name == "nt" else 4
        num_workers = (
            int(num_workers_override)
            if num_workers_override is not None
            else int(train_cfg.get("num_workers", default_nw))
        )

    loaders: Dict[str, DataLoader] = {}
    has_mask = bool(data_cfg.get("has_mask", True))
    cls_mode = str(data_cfg.get("cls_mode", "multilabel"))
    num_cls = int(data_cfg.get("num_cls_classes", 3))
    num_seg = int(data_cfg.get("num_seg_classes", 4 if has_mask else 0))
    num_det = int(data_cfg.get("num_det_classes", 3))

    for idx, split in enumerate(splits):
        is_train = split == "train"
        if dry_run:
            ds = SyntheticMultiTaskDataset(
                num_samples=4,
                input_size=input_size,
                cls_mode=cls_mode,
                num_cls_classes=num_cls,
                num_seg_classes=num_seg,
                num_det_classes=num_det,
                has_mask=has_mask,
                seed=seed + idx * 100,
            )
        else:
            split_file = resolve_path(data_cfg["split_file"], base_dir=REPO_ROOT)
            data_root = resolve_path(data_cfg["root"], base_dir=REPO_ROOT)
            ds = IndustrialMultiTaskDataset(
                split_json=split_file,
                data_root=data_root,
                split=split,
                input_size=input_size,
                tasks=tasks,
                is_train=is_train,
            )

        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available() and not dry_run,
            drop_last=False,
            collate_fn=multitask_collate_fn,
            worker_init_fn=seed_worker if num_workers > 0 else None,
            generator=make_generator(seed + idx) if is_train else None,
            persistent_workers=(num_workers > 0),
            timeout=180 if num_workers > 0 else 0,
        )
    return loaders


def load_experiment_config(
    config_path: str,
    dataset_config: Optional[str] = None,
    overrides: Optional[Sequence[str]] = None,
    data_root: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Load experiment YAML with optional dataset config swap (merging data & dataset train budget)."""
    cfg = load_config(config_path=config_path)
    if dataset_config:
        ds_cfg = load_config(config_path=dataset_config)
        if "data" in ds_cfg:
            cfg["data"] = copy.deepcopy(ds_cfg["data"])
        if "train" in ds_cfg:
            cfg["train"] = deep_merge(cfg.get("train", {}), ds_cfg["train"])
        if not bool(cfg.get("data", {}).get("has_mask", True)):
            cfg.setdefault("model", {}).setdefault("heads", {}).setdefault("det", {})[
                "use_mask_guided_assign"
            ] = False
            tasks = cfg.get("model", {}).get("tasks", [])
            if "seg" in tasks:
                cfg["model"]["tasks"] = [t for t in tasks if t != "seg"]
    if overrides:
        from utils.config import apply_dot_overrides

        cfg = apply_dot_overrides(cfg, overrides)
    if data_root is not None:
        cfg.setdefault("data", {})["root"] = Path(data_root).as_posix()
    if output_dir is not None:
        cfg.setdefault("experiment", {})["output_dir"] = Path(output_dir).as_posix()
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train DC-MTNet or baseline MTL/STL models.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="Optional dataset YAML (e.g. configs/datasets/kolektor_sdd2.yaml) to swap dataset/budget cleanly.",
    )
    parser.add_argument(
        "--override",
        action="extend",
        nargs="+",
        default=[],
        help="Dot-notation config overrides, e.g. train.seed=3407 data.root=/home/featurize/data",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override data.root path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Explicit run output directory.")
    parser.add_argument("--resume", type=str, default=None, help="Path to last.pth for lossless resume.")
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Path to pretrained checkpoint (e.g. Severstal best.pth) for cross-domain transfer init.",
    )
    parser.add_argument(
        "--init-skip-heads",
        action="store_true",
        help="When using --init-from, skip all task head weights even if shapes match.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast 1-epoch synthetic data dry-run (no real dataset I/O, pretrained=False).",
    )
    parser.add_argument(
        "--dry-run-size",
        type=int,
        default=128,
        help="Synthetic square resolution for --dry-run (default: 128).",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    return parser


def run_train(args: argparse.Namespace) -> Dict[str, Any]:
    if args.resume and args.init_from:
        raise ValueError("Cannot specify both --resume and --init-from simultaneously.")

    cfg = load_experiment_config(
        config_path=args.config,
        dataset_config=args.dataset_config,
        overrides=args.override,
        data_root=args.data_root,
        output_dir=args.output_dir,
    )
    seed = resolve_seed(cfg)
    seed_everything(seed, deterministic=bool(cfg.get("train", {}).get("deterministic", False)))

    if args.dry_run:
        cfg.setdefault("model", {})["pretrained"] = False
        cfg.setdefault("train", {})["epochs"] = 1
        cfg["train"]["use_tensorboard"] = False

    device = resolve_device(args.device)
    out_dir = resolve_output_dir(cfg, args.output_dir, seed=seed)

    model = build_mtl_model(cfg)
    transfer_info = None
    if args.init_from:
        transfer_info = load_pretrained_transfer_weights(
            model, Path(args.init_from), skip_heads=bool(args.init_skip_heads)
        )

    tasks = list(model.tasks)
    loss_bundle = build_loss_bundle(cfg, tasks)
    weighter = build_task_weighter(cfg, tasks)
    rectifier = build_grad_rectifier(cfg, tasks)
    evaluator = build_evaluator(cfg, tasks)

    loaders = build_dataloaders(
        cfg=cfg,
        tasks=tasks,
        seed=seed,
        dry_run=bool(args.dry_run),
        dry_run_size=int(args.dry_run_size),
        num_workers_override=args.num_workers,
        splits=("train", "val", "test"),
    )

    trainer = Trainer(
        model=model,
        loss_bundle=loss_bundle,
        weighter=weighter,
        rectifier=rectifier,
        evaluator=evaluator,
        cfg=cfg,
        output_dir=out_dir,
        device=device,
    )

    summary = trainer.fit(
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        test_loader=loaders["test"],
        resume_path=args.resume,
    )
    if transfer_info is not None:
        summary["init_from"] = transfer_info
        with (out_dir / "test_summary.json").open("w", encoding="utf-8") as f:
            import json

            json.dump(summary, f, indent=2, ensure_ascii=False)

    print(
        f"[train] Done -> {out_dir} | best_epoch={summary['best_epoch']} | "
        f"best_composite={summary['best_composite_score']:.4f} | "
        f"det_backend={summary.get('det_eval_backend')}"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_train(args)


if __name__ == "__main__":
    main()
