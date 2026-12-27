#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC-MTNet mechanism diagnostics CLI (E3 / E7): Stage 1-4 grad curves, CKA, 6-panel vis, Failure Cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.datasets import multitask_collate_fn
from engine.diagnostics import DiagnosticsEngine
from engine.evaluator import build_evaluator
from models.baselines.mtl_architectures import build_mtl_model
from train import build_dataloaders, load_experiment_config, resolve_device, resolve_seed
from utils.config import load_config
from utils.seed import seed_everything


def select_six_panel_indices(dataset: Any, target_n: int) -> List[int]:
    """Select up to target_n sample indices prioritizing defective samples round-robin across classes.

    Falls back to non-defective samples only if fewer than target_n foreground-defect samples exist.
    """
    total = len(dataset)
    if total == 0 or target_n <= 0:
        return []

    by_class: Dict[int, List[int]] = {}
    fallback: List[int] = []

    records = getattr(dataset, "records", None)
    if isinstance(records, list) and len(records) == total:
        cls_mode = str(getattr(dataset, "cls_mode", "multilabel"))
        for idx, rec in enumerate(records):
            boxes = rec.get("boxes") or []
            det_labels = rec.get("det_labels") or []
            cls_lbl = rec.get("cls_label")
            has_fg = len(boxes) > 0
            cls_keys: List[int] = []

            if det_labels:
                cls_keys = sorted({int(c) for c in det_labels})
            elif cls_lbl is not None:
                if isinstance(cls_lbl, (list, tuple)):
                    cls_keys = [i for i, v in enumerate(cls_lbl) if float(v) > 0.5]
                    if cls_keys:
                        has_fg = True
                else:
                    c_int = int(cls_lbl)
                    if cls_mode in ("binary", "multiclass_with_normal"):
                        if c_int > 0:
                            has_fg = True
                            cls_keys = [c_int - 1]
                    elif c_int >= 0 and has_fg:
                        cls_keys = [c_int]

            if has_fg:
                primary_c = min(cls_keys, key=lambda c: (len(by_class.get(c, [])), c)) if cls_keys else 0
                by_class.setdefault(primary_c, []).append(idx)
            else:
                fallback.append(idx)
    else:
        for idx in range(total):
            item = dataset[idx]
            det_boxes = item.get("det_boxes")
            det_labels = item.get("det_labels")
            seg_mask = item.get("seg_mask")
            has_boxes = det_boxes is not None and int(det_boxes.shape[0]) > 0
            has_mask_fg = seg_mask is not None and bool((seg_mask > 0).any())

            if has_boxes or has_mask_fg:
                cls_keys = []
                if has_boxes and det_labels is not None and int(det_labels.shape[0]) > 0:
                    cls_keys = sorted({int(v) for v in det_labels.detach().cpu().tolist()})
                elif has_mask_fg and seg_mask is not None:
                    fg_vals = torch.unique(seg_mask[seg_mask > 0]).detach().cpu().tolist()
                    cls_keys = sorted({max(0, int(v) - 1) for v in fg_vals})
                primary_c = min(cls_keys, key=lambda c: (len(by_class.get(c, [])), c)) if cls_keys else 0
                by_class.setdefault(primary_c, []).append(idx)
            else:
                fallback.append(idx)

    selected: List[int] = []
    class_order = sorted(by_class.keys())
    pointers = {c: 0 for c in class_order}
    while len(selected) < target_n:
        progressed = False
        for c in class_order:
            ptr = pointers[c]
            if ptr < len(by_class[c]):
                selected.append(by_class[c][ptr])
                pointers[c] = ptr + 1
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break

    if len(selected) < target_n:
        selected.extend(fallback[: target_n - len(selected)])
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run E3/E7 mechanism diagnostics and interpretability plots.")
    parser.add_argument("--config", type=str, required=True, help="Path to model/experiment YAML config.")
    parser.add_argument("--dataset-config", type=str, default=None, help="Optional dataset YAML override.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to DC-MTNet best.pth.")
    parser.add_argument("--baseline-config", type=str, default=None, help="Optional baseline YAML (e.g., Hard-Sharing).")
    parser.add_argument("--baseline-checkpoint", type=str, default=None, help="Optional baseline best.pth.")
    parser.add_argument(
        "--grad-csv",
        action="extend",
        nargs="+",
        default=[],
        help="Optional label=path pairs to grad_conflicts.csv files for Stage 1-4 comparison curves.",
    )
    parser.add_argument("--override", action="extend", nargs="+", default=[])
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"))
    parser.add_argument("--max-cka-batches", type=int, default=20)
    parser.add_argument("--num-six-panel", type=int, default=6)
    parser.add_argument("--top-k-failures", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    return parser


def run_diagnose(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_experiment_config(
        config_path=args.config,
        dataset_config=args.dataset_config,
        overrides=args.override,
        data_root=args.data_root,
    )
    seed = resolve_seed(cfg)
    seed_everything(seed)
    if args.dry_run:
        cfg.setdefault("model", {})["pretrained"] = False

    device = resolve_device(args.device)
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    elif args.checkpoint:
        out_dir = Path(args.checkpoint).resolve().parent / "diagnostics"
    else:
        out_dir = (REPO_ROOT / "outputs" / "diagnostics").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_mtl_model(cfg)
    if args.checkpoint:
        ckpt = torch.load(Path(args.checkpoint).resolve(), map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.to(device).eval()

    baseline_model = None
    if args.baseline_config:
        base_cfg = load_experiment_config(
            config_path=args.baseline_config,
            dataset_config=args.dataset_config,
            data_root=args.data_root,
        )
        if args.dry_run:
            base_cfg.setdefault("model", {})["pretrained"] = False
        baseline_model = build_mtl_model(base_cfg)
        if args.baseline_checkpoint:
            b_ckpt = torch.load(Path(args.baseline_checkpoint).resolve(), map_location=device, weights_only=False)
            baseline_model.load_state_dict(b_ckpt.get("model_state_dict", b_ckpt))
        baseline_model.to(device).eval()

    tasks = list(model.tasks)
    loaders = build_dataloaders(
        cfg=cfg,
        tasks=tasks,
        seed=seed,
        dry_run=bool(args.dry_run),
        dry_run_size=int(args.dry_run_size),
        num_workers_override=args.num_workers,
        splits=(args.split,),
    )
    loader = loaders[args.split]
    use_amp = bool(cfg.get("train", {}).get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.get("train", {}).get("amp_dtype", "fp16")).lower() == "bf16" else torch.float16

    manifest: Dict[str, Any] = {"output_dir": str(out_dir), "artifacts": {}}

    # 1. Stage 1-4 Gradient Conflict Curves
    grad_sources: Dict[str, Path] = {}
    for entry in args.grad_csv:
        if "=" in entry:
            label, path_str = entry.split("=", 1)
            p = Path(path_str).resolve()
            if p.is_file():
                grad_sources[label.strip()] = p
        else:
            p = Path(entry).resolve()
            if p.is_file():
                grad_sources[p.parent.name] = p

    if not grad_sources and args.checkpoint:
        auto_csv = Path(args.checkpoint).resolve().parent / "grad_conflicts.csv"
        if auto_csv.is_file():
            grad_sources[cfg.get("experiment", {}).get("name", "DC-MTNet")] = auto_csv

    if grad_sources:
        grad_png = DiagnosticsEngine.plot_grad_conflict_curves(
            grad_sources, out_dir / "grad_conflict_curves.png"
        )
        manifest["artifacts"]["grad_conflict_curves"] = str(grad_png)

    # 2. Stage 1-4 Cross-Task Linear CKA Matrices (model + optional baseline) & GCTI alphas
    cka_batches = 2 if args.dry_run else int(args.max_cka_batches)
    cka_res = DiagnosticsEngine.extract_and_plot_cka_matrices(
        model=model,
        dataloader=loader,
        device=device,
        save_dir=out_dir / "cka",
        max_batches=cka_batches,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    manifest["artifacts"]["cka_summary"] = cka_res["json_path"]
    manifest["artifacts"]["cka_figure"] = cka_res["figure_path"]

    if baseline_model is not None and args.baseline_checkpoint:
        base_cka = DiagnosticsEngine.extract_and_plot_cka_matrices(
            model=baseline_model,
            dataloader=loader,
            device=device,
            save_dir=out_dir / "cka_baseline",
            max_batches=cka_batches,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        manifest["artifacts"]["cka_baseline_summary"] = base_cka["json_path"]
        manifest["artifacts"]["cka_baseline_figure"] = base_cka["figure_path"]

    adapter_bank = getattr(model, "adapter_bank", None)
    if (
        adapter_bank is not None
        and getattr(adapter_bank, "use_gcti", False)
        and hasattr(adapter_bank, "stage_gcti")
    ):
        gcti_payload = {
            f"stage{s_idx + 1}": {k: float(p.detach().cpu().item()) for k, p in gcti.alphas.items()}
            for s_idx, gcti in enumerate(adapter_bank.stage_gcti)
        }
        gcti_path = out_dir / "gcti_alphas.json"
        with gcti_path.open("w", encoding="utf-8") as f:
            json.dump(gcti_payload, f, indent=2, ensure_ascii=False)
        manifest["artifacts"]["gcti_alphas"] = str(gcti_path)

    # 3. 6-Panel Visual Explainability Comparisons (defect-first, class round-robin)
    six_dir = out_dir / "six_panel"
    six_dir.mkdir(parents=True, exist_ok=True)
    six_paths: List[str] = []
    target_n = min(2, int(args.num_six_panel)) if args.dry_run else int(args.num_six_panel)
    selected_indices = select_six_panel_indices(loader.dataset, target_n=target_n)
    for produced, ds_idx in enumerate(selected_indices):
        item = loader.dataset[ds_idx]
        single_batch = multitask_collate_fn([item])
        sid = single_batch.get("meta", [{}])[0].get("sample_id", f"idx_{produced:02d}")
        safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sid)).strip("_") or f"idx_{produced:02d}"
        p = DiagnosticsEngine.generate_six_panel_comparison(
            model=model,
            batch=single_batch,
            save_path=six_dir / f"six_panel_{produced:02d}_{safe_sid}.png",
            device=device,
            sample_idx=0,
            baseline_model=baseline_model,
        )
        six_paths.append(str(p))
    manifest["artifacts"]["six_panel_figures"] = six_paths

    # 4. Top-K Failure Cases Mining
    evaluator = build_evaluator(cfg, tasks)
    eval_res = evaluator.evaluate(
        model=model,
        dataloader=loader,
        device=device,
        use_amp=use_amp,
        collect_per_sample=True,
        keep_vis_arrays=True,
    )
    top_k = min(2, int(args.top_k_failures)) if args.dry_run else int(args.top_k_failures)
    fail_res = DiagnosticsEngine.export_failure_cases(
        eval_res.get("per_sample", []),
        save_dir=out_dir / "failure_cases",
        top_k=top_k,
    )
    manifest["artifacts"]["failure_cases_json"] = fail_res["json_path"]
    manifest["artifacts"]["failure_cases_images"] = fail_res["saved_images"]

    manifest_path = out_dir / "diagnostics_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[diagnose] Completed -> {manifest_path}")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_diagnose(args)


if __name__ == "__main__":
    main()
