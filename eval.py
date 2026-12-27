#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DC-MTNet unified evaluation CLI (standard test, E4 Industrial-C 5x5, E6 fvcore efficiency profiling)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.corruptions import CORRUPTION_TYPES, SEVERITY_LEVELS
from data.mask_to_box import MorphBoxConfig
from engine.evaluator import build_evaluator
from models.baselines.mtl_architectures import build_mtl_model
from train import build_dataloaders, load_experiment_config, resolve_device, resolve_seed
from utils.config import load_config
from utils.profiler import profile_model_efficiency
from utils.seed import seed_everything


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained DC-MTNet / baseline checkpoints.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config or config_resolved.yaml.")
    parser.add_argument("--dataset-config", type=str, default=None, help="Optional dataset YAML override.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to best.pth checkpoint.")
    parser.add_argument(
        "--override",
        action="extend",
        nargs="+",
        default=[],
        help="Dot-notation config overrides.",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override data.root path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to write JSON evaluation outputs.")
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"))
    parser.add_argument("--industrial-c", action="store_true", help="Run E4 Industrial-C corruption benchmark.")
    parser.add_argument(
        "--seg-postproc-eval",
        action="store_true",
        help="Evaluate zero-training STL-Seg + mask morphological post-processing (->Cls/Det) baseline.",
    )
    parser.add_argument(
        "--no-overwrite-summary",
        action="store_true",
        help="Do not overwrite an existing test_summary.json in output_dir (protects multi-seed metadata).",
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=list(CORRUPTION_TYPES),
        help="Corruption subset for --industrial-c (default: all 5).",
    )
    parser.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=list(SEVERITY_LEVELS),
        help="Severity levels for --industrial-c (default: 1 2 3 4 5).",
    )
    parser.add_argument("--profile", action="store_true", help="Run E6 fvcore FLOPs/Params/VRAM/FPS profiling.")
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Run E6 efficiency profiling only without loading dataset or running evaluation.",
    )
    parser.add_argument("--profile-warmup", type=int, default=20)
    parser.add_argument("--profile-iters", type=int, default=100)
    parser.add_argument(
        "--profile-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("H", "W"),
        help="Optional explicit [H W] resolution for --profile.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Synthetic zero-I/O dry-run mode.")
    parser.add_argument("--dry-run-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | cpu")
    parser.add_argument("--num-workers", type=int, default=None)
    return parser


def run_eval(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = load_experiment_config(
        config_path=args.config,
        dataset_config=args.dataset_config,
        overrides=args.override,
        data_root=args.data_root,
        output_dir=args.output_dir,
    )
    seed = resolve_seed(cfg)
    seed_everything(seed)

    if args.dry_run:
        cfg.setdefault("model", {})["pretrained"] = False

    device = resolve_device(args.device)
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    elif args.checkpoint:
        out_dir = Path(args.checkpoint).resolve().parent
    else:
        out_dir = (REPO_ROOT / "outputs" / "eval_run").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_mtl_model(cfg)
    if args.checkpoint:
        ckpt_p = Path(args.checkpoint).resolve()
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.to(device).eval()

    tasks = list(model.tasks)
    if args.profile_only:
        raw_sz = args.profile_size or cfg.get("data", {}).get("input_size", [256, 256])
        prof_hw = (int(raw_sz[0]), int(raw_sz[1]))
        prof = profile_model_efficiency(
            model=model,
            input_hw=prof_hw,
            device=device,
            warmup=int(args.profile_warmup),
            iters=int(args.profile_iters),
        )
        prof_path = out_dir / "efficiency_profile.json"
        with prof_path.open("w", encoding="utf-8") as f:
            json.dump(prof, f, indent=2, ensure_ascii=False)
        print(
            f"[profile] {prof_hw} | Params={prof['total_params_m']:.2f}M | "
            f"FLOPs={prof['flops_g']}G ({prof['flops_backend']}) | FPS={prof['fps']:.1f}"
        )
        return {"efficiency_profile": prof, "efficiency_profile_path": str(prof_path)}

    evaluator = build_evaluator(cfg, tasks)
    loaders = build_dataloaders(
        cfg=cfg,
        tasks=tasks,
        seed=seed,
        dry_run=bool(args.dry_run),
        dry_run_size=int(args.dry_run_size),
        num_workers_override=args.num_workers,
        splits=(args.split,),
    )
    eval_loader = loaders[args.split]

    use_amp = bool(cfg.get("train", {}).get("amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if str(cfg.get("train", {}).get("amp_dtype", "fp16")).lower() == "bf16" else torch.float16

    if args.seg_postproc_eval:
        data_cfg = cfg.get("data", {})
        morph_raw = data_cfg.get("morph_box") or {}
        morph_cfg = MorphBoxConfig(
            close_kernel=int(morph_raw.get("close_kernel", 3)),
            min_area_px=int(morph_raw.get("min_area_px", 16)),
            min_box_side=int(morph_raw.get("min_box_side", 2)),
            merge_distance_px=int(morph_raw.get("merge_distance_px", 4)),
            merge_containment_thresh=float(morph_raw.get("merge_containment_thresh", 0.70)),
        )
        post_tasks = ["cls", "seg", "det"] if int(data_cfg.get("num_det_classes", 0)) > 0 else ["cls", "seg"]
        post_evaluator = build_evaluator(cfg, post_tasks)
        post_metrics = post_evaluator.evaluate_seg_postproc(
            model=model,
            dataloader=eval_loader,
            device=device,
            morph_cfg=morph_cfg,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            collect_per_sample=True,
        )
        post_per_sample = post_metrics.pop("per_sample", None)
        post_summary = {
            "experiment_name": f"{cfg.get('experiment', {}).get('name', out_dir.name)}_postproc",
            "source_experiment": cfg.get("experiment", {}).get("name", out_dir.name),
            "dataset": data_cfg.get("name", "unknown"),
            "backbone": cfg.get("model", {}).get("backbone", "convnext_tiny"),
            "seed": seed,
            "tasks": post_tasks,
            "eval_split": args.split,
            "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
            "det_eval_backend": post_metrics.get("det_eval_backend"),
            "timing": post_metrics.get("timing"),
            "test_metrics": post_metrics,
        }
        post_path = out_dir / "seg_postproc_summary.json"
        with post_path.open("w", encoding="utf-8") as f:
            json.dump(post_summary, f, indent=2, ensure_ascii=False)
        if post_per_sample is not None:
            with (out_dir / "seg_postproc_per_sample.json").open("w", encoding="utf-8") as f:
                json.dump(post_per_sample, f, indent=2, ensure_ascii=False)
        timing = post_metrics.get("timing", {})
        print(
            f"[seg-postproc] Split={args.split} | composite={post_metrics['composite_score']:.4f} | "
            f"primary={post_metrics['primary_scores']} | "
            f"total={timing.get('avg_total_ms', 0.0):.2f}ms ({timing.get('end_to_end_fps', 0.0):.1f} FPS) | "
            f"det_backend={post_metrics.get('det_eval_backend')}"
        )
        return {"seg_postproc_summary": post_summary, "seg_postproc_path": str(post_path)}

    test_metrics = evaluator.evaluate(
        model=model,
        dataloader=eval_loader,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        collect_per_sample=(args.split == "test"),
        keep_vis_arrays=False,
    )
    per_sample = test_metrics.pop("per_sample", None)

    summary_path = out_dir / "test_summary.json"
    summary_exists = summary_path.is_file()
    skip_summary_write = bool(args.no_overwrite_summary) or (bool(args.industrial_c) and summary_exists)

    if per_sample is not None and (not skip_summary_write or not (out_dir / "per_sample_eval.json").is_file()):
        with (out_dir / "per_sample_eval.json").open("w", encoding="utf-8") as f:
            json.dump(per_sample, f, indent=2, ensure_ascii=False)

    summary: Dict[str, Any] = {}
    if summary_exists:
        with summary_path.open("r", encoding="utf-8") as f:
            summary = json.load(f)

    if not skip_summary_write:
        summary.update(
            {
                "experiment_name": cfg.get("experiment", {}).get("name", out_dir.name),
                "dataset": cfg.get("data", {}).get("name", "unknown"),
                "model_name": cfg.get("model", {}).get("name", "dc_mtnet"),
                "backbone": cfg.get("model", {}).get("backbone", "convnext_tiny"),
                "adapter_type": cfg.get("model", {}).get("adapter", {}).get("type", "foda"),
                "weighting_method": cfg.get("optim", {}).get("weighting", {}).get("method", "udw"),
                "rectifier_method": cfg.get("optim", {}).get("grad_rectifier", {}).get("method", "lcgr"),
                "seed": seed,
                "tasks": tasks,
                "eval_split": args.split,
                "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
                "det_eval_backend": test_metrics.get("det_eval_backend"),
                "test_metrics": test_metrics,
            }
        )
        if "best_composite_score" not in summary:
            summary["best_composite_score"] = float(test_metrics["composite_score"])

        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    result_bundle: Dict[str, Any] = {"test_summary": summary, "test_summary_path": str(summary_path)}

    if args.industrial_c:
        ind_c = evaluator.evaluate_industrial_c(
            model=model,
            dataset=eval_loader.dataset,
            device=device,
            batch_size=int(eval_loader.batch_size or 4),
            num_workers=0 if args.dry_run else int(eval_loader.num_workers),
            corruptions=args.corruptions,
            severities=args.severities,
            base_seed=seed,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            clean_metrics=test_metrics,
        )
        ind_c_path = out_dir / "industrial_c_summary.json"
        with ind_c_path.open("w", encoding="utf-8") as f:
            json.dump(ind_c, f, indent=2, ensure_ascii=False)
        result_bundle["industrial_c"] = ind_c
        result_bundle["industrial_c_path"] = str(ind_c_path)

    if args.profile:
        raw_sz = args.profile_size or cfg.get("data", {}).get("input_size", [256, 256])
        prof_hw = (
            (int(args.dry_run_size), int(args.dry_run_size))
            if (args.dry_run and not args.profile_size)
            else (int(raw_sz[0]), int(raw_sz[1]))
        )
        warmup = 1 if args.dry_run else int(args.profile_warmup)
        iters = 3 if args.dry_run else int(args.profile_iters)
        prof = profile_model_efficiency(
            model=model, input_hw=prof_hw, device=device, warmup=warmup, iters=iters
        )
        prof_path = out_dir / "efficiency_profile.json"
        with prof_path.open("w", encoding="utf-8") as f:
            json.dump(prof, f, indent=2, ensure_ascii=False)
        result_bundle["efficiency_profile"] = prof
        result_bundle["efficiency_profile_path"] = str(prof_path)

    print(
        f"[eval] Split={args.split} | composite={test_metrics['composite_score']:.4f} | "
        f"primary={test_metrics['primary_scores']} | det_backend={test_metrics.get('det_eval_backend')}"
    )
    return result_bundle


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
