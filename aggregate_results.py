#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-seed result aggregator: Mean +- Std, Delta_m vs same-backbone STL, paired t-test/Wilcoxon, CSV/MD/LaTeX."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from metrics.mtl_summary import (
    compute_delta_m,
    compute_sample_level_significance,
    extract_primary_task_scores,
    paired_significance_test,
    summarize_multiseed,
)

REPORT_FIELDS: List[Tuple[str, str]] = [
    ("cls.acc", "Cls Acc"),
    ("cls.macro_f1", "Cls Macro-F1"),
    ("cls.roc_auc", "Cls AUC"),
    ("cls.ap", "Cls AP"),
    ("seg.fg_iou", "Seg fg-IoU"),
    ("seg.mIoU", "Seg mIoU"),
    ("seg.macro_dice", "Seg Dice"),
    ("det.mAP50", "Det mAP@50"),
    ("det.mAP50_95", "Det mAP@50:95"),
    ("composite_score", "Composite"),
]


def _extract_run_metrics(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Extract canonical test metrics (falling back to last_val_metrics if test_metrics absent)."""
    m = payload.get("test_metrics") or payload.get("last_val_metrics") or {}
    out: Dict[str, Any] = {}
    for sec in ("cls", "seg", "det"):
        if sec in m and isinstance(m[sec], dict):
            out[sec] = {
                k: float(v)
                for k, v in m[sec].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            }
    if "composite_score" in m:
        out["composite_score"] = float(m["composite_score"])
    elif "best_composite_score" in payload:
        out["composite_score"] = float(payload["best_composite_score"])
    else:
        out["composite_score"] = 0.0
    return out


def _escape_latex(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def _is_fewshot_experiment(exp_name: str) -> bool:
    low = str(exp_name).lower()
    return low.startswith("e5_fewshot") or ("fewshot" in low)


def _format_directional_sig(stars: str, mean_diff: float) -> str:
    """Annotate statistical significance direction relative to reference (ref - other)."""
    if not stars:
        return ""
    sign = "+" if mean_diff > 0 else ("-" if mean_diff < 0 else "")
    return f"{sign}{stars}"


def _infer_dataset_from_name(exp_name: str) -> str:
    low = str(exp_name).lower()
    for ds in ("neu_seg", "kolektor_sdd2", "magnetic_tile", "severstal", "pku_pcb"):
        if ds in low:
            return ds
    return "unknown"


def _aggregate_e4_industrial_c(
    out_root: Path,
    save_root: Path,
    seed_set: Optional[set],
    min_seeds: int = 1,
) -> Tuple[List[Dict[str, Any]], Path, Path]:
    """Scan industrial_c_summary.json files and export multi-seed mRR CSV & Markdown tables."""
    ic_files = sorted(out_root.rglob("industrial_c_summary.json"))
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for ic_path in ic_files:
        try:
            with ic_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        sibling_summary: Dict[str, Any] = {}
        sib_path = ic_path.parent / "test_summary.json"
        if sib_path.is_file():
            try:
                with sib_path.open("r", encoding="utf-8") as f:
                    sibling_summary = json.load(f)
            except Exception:
                sibling_summary = {}

        seed_val: Optional[int] = None
        if "seed" in sibling_summary:
            seed_val = int(sibling_summary["seed"])
        elif "seed" in payload:
            seed_val = int(payload["seed"])
        else:
            m = re.match(r"^seed_(\d+)$", ic_path.parent.name)
            seed_val = int(m.group(1)) if m else 42

        if seed_set is not None and seed_val not in seed_set:
            continue

        exp_name = str(
            sibling_summary.get("experiment_name")
            or payload.get("experiment_name")
            or (ic_path.parent.parent.name if ic_path.parent.name.startswith("seed_") else ic_path.parent.name)
        )
        dataset = str(
            sibling_summary.get("dataset")
            or payload.get("dataset")
            or _infer_dataset_from_name(exp_name)
        )

        mrr_by_task = payload.get("mRR_by_task") or {}
        metrics: Dict[str, Any] = {
            "mRR_composite": float(payload.get("mRR_composite", 0.0)),
            "mRR_by_task": {
                str(k): float(v)
                for k, v in mrr_by_task.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            },
        }
        groups.setdefault((dataset, exp_name), []).append({"seed": seed_val, "metrics": metrics})

    min_s = max(1, int(min_seeds))
    e4_entries: List[Dict[str, Any]] = []
    for (dataset, exp_name), runs in sorted(groups.items()):
        if len(runs) < min_s:
            continue
        runs.sort(key=lambda r: r["seed"])
        agg = summarize_multiseed([r["metrics"] for r in runs])
        e4_entries.append(
            {
                "dataset": dataset,
                "experiment_name": exp_name,
                "seeds": [r["seed"] for r in runs],
                "num_seeds": len(runs),
                "aggregated": agg,
            }
        )

    csv_path = save_root / "e4_industrial_c_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "experiment_name", "num_seeds", "mRR_composite", "mRR_cls", "mRR_seg", "mRR_det"])
        for e in e4_entries:
            agg = e["aggregated"]
            writer.writerow(
                [
                    e["dataset"],
                    e["experiment_name"],
                    e["num_seeds"],
                    agg["mRR_composite"]["formatted"] if "mRR_composite" in agg else "-",
                    agg["mRR_by_task.cls"]["formatted"] if "mRR_by_task.cls" in agg else "-",
                    agg["mRR_by_task.seg"]["formatted"] if "mRR_by_task.seg" in agg else "-",
                    agg["mRR_by_task.det"]["formatted"] if "mRR_by_task.det" in agg else "-",
                ]
            )

    md_path = save_root / "e4_industrial_c_table.md"
    md_lines = [
        "# E4 Industrial-C Corruption Robustness Summary (mRR)",
        "",
        "| Dataset | Experiment | Seeds | mRR Composite | mRR Cls | mRR Seg | mRR Det |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in e4_entries:
        agg = e["aggregated"]
        md_lines.append(
            "| "
            + " | ".join(
                [
                    e["dataset"],
                    e["experiment_name"],
                    str(e["num_seeds"]),
                    agg["mRR_composite"]["formatted"] if "mRR_composite" in agg else "-",
                    agg["mRR_by_task.cls"]["formatted"] if "mRR_by_task.cls" in agg else "-",
                    agg["mRR_by_task.seg"]["formatted"] if "mRR_by_task.seg" in agg else "-",
                    agg["mRR_by_task.det"]["formatted"] if "mRR_by_task.det" in agg else "-",
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return e4_entries, csv_path, md_path


def _aggregate_e6_efficiency(
    out_root: Path,
    save_root: Path,
) -> Tuple[List[Dict[str, Any]], Path, Path]:
    """Scan efficiency_profile.json files and export E6 efficiency CSV & Markdown tables."""
    ef_files = sorted(out_root.rglob("efficiency_profile.json"))
    profiles: List[Dict[str, Any]] = []

    for ef_path in ef_files:
        try:
            with ef_path.open("r", encoding="utf-8") as f:
                prof = json.load(f)
        except Exception:
            continue

        if ef_path.parent.parent.name == "efficiency_profiles":
            prof_name = ef_path.parent.name
        else:
            sib_path = ef_path.parent / "test_summary.json"
            if sib_path.is_file():
                try:
                    sib = json.loads(sib_path.read_text(encoding="utf-8"))
                    prof_name = f"{sib.get('experiment_name', ef_path.parent.parent.name)}/seed_{sib.get('seed', 42)}"
                except Exception:
                    prof_name = ef_path.parent.relative_to(out_root).as_posix()
            else:
                prof_name = ef_path.parent.relative_to(out_root).as_posix()

        hw = prof.get("input_hw", [0, 0])
        hw_str = f"{int(hw[0])}x{int(hw[1])}" if isinstance(hw, list) and len(hw) == 2 else str(hw)
        flops_raw = prof.get("flops_g")
        flops_val = float(flops_raw) if isinstance(flops_raw, (int, float)) and math.isfinite(float(flops_raw)) else None

        profiles.append(
            {
                "profile": prof_name,
                "input_hw": hw_str,
                "total_params_m": float(prof.get("total_params_m", 0.0)),
                "adapter_ratio_pct": float(prof.get("adapter_ratio_pct", 0.0)),
                "flops_g": flops_val,
                "flops_backend": str(prof.get("flops_backend", "unknown")),
                "peak_vram_mb": float(prof.get("peak_vram_mb", 0.0)),
                "latency_ms": float(prof.get("latency_ms", 0.0)),
                "fps": float(prof.get("fps", 0.0)),
                "path": str(ef_path),
            }
        )

    profiles.sort(key=lambda r: (r["profile"], r["input_hw"]))

    csv_path = save_root / "e6_efficiency_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "profile",
                "input_hw",
                "total_params_m",
                "adapter_ratio_pct",
                "flops_g",
                "flops_backend",
                "peak_vram_mb",
                "latency_ms",
                "fps",
            ]
        )
        for p in profiles:
            writer.writerow(
                [
                    p["profile"],
                    p["input_hw"],
                    f"{p['total_params_m']:.3f}",
                    f"{p['adapter_ratio_pct']:.2f}",
                    f"{p['flops_g']:.3f}" if p["flops_g"] is not None else "-",
                    p["flops_backend"],
                    f"{p['peak_vram_mb']:.1f}",
                    f"{p['latency_ms']:.2f}",
                    f"{p['fps']:.1f}",
                ]
            )

    md_path = save_root / "e6_efficiency_table.md"
    md_lines = [
        "# E6 Inference Efficiency & Edge Deployment Benchmark",
        "",
        "| Profile | Input (HxW) | Params (M) | Adapter (%) | FLOPs (G) | Backend | Peak VRAM (MB) | Latency (ms) | FPS |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in profiles:
        flops_str = f"{p['flops_g']:.3f}" if p["flops_g"] is not None else "-"
        md_lines.append(
            "| "
            + " | ".join(
                [
                    p["profile"],
                    p["input_hw"],
                    f"{p['total_params_m']:.3f}",
                    f"{p['adapter_ratio_pct']:.2f}%",
                    flops_str,
                    p["flops_backend"],
                    f"{p['peak_vram_mb']:.1f}",
                    f"{p['latency_ms']:.2f}",
                    f"{p['fps']:.1f}",
                ]
            )
            + " |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return profiles, csv_path, md_path


def _load_merged_per_sample(
    per_sample_by_seed: Dict[int, Path],
    seeds: Sequence[int],
) -> List[Dict[str, Any]]:
    """Load & merge per_sample_eval.json across matched seeds without pseudo-replication.

    Continuous sample_fg_dice is averaged across matched seeds per sample_id; binary cls_correct
    uses majority voting across all matched seeds (identically preserving the single value when
    only 1 seed is matched), and has_fg_gt is passed through when present.
    """
    valid_seeds = [s for s in sorted(seeds) if s in per_sample_by_seed and per_sample_by_seed[s].is_file()]
    if not valid_seeds:
        return []

    by_seed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for s in valid_seeds:
        try:
            raw = json.loads(per_sample_by_seed[s].read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, list):
            by_seed[s] = {str(r["sample_id"]): r for r in raw if isinstance(r, dict) and "sample_id" in r}

    loaded_seeds = sorted(by_seed.keys())
    if not loaded_seeds:
        return []

    common_ids = sorted(set.intersection(*(set(by_seed[s].keys()) for s in loaded_seeds)))
    merged: List[Dict[str, Any]] = []
    for sid in common_ids:
        dice_vals = [
            float(by_seed[s][sid]["sample_fg_dice"])
            for s in loaded_seeds
            if isinstance(by_seed[s][sid].get("sample_fg_dice"), (int, float))
            and not isinstance(by_seed[s][sid].get("sample_fg_dice"), bool)
            and math.isfinite(float(by_seed[s][sid]["sample_fg_dice"]))
        ]
        cls_vals = [
            bool(by_seed[s][sid]["cls_correct"])
            for s in loaded_seeds
            if by_seed[s][sid].get("cls_correct") is not None
        ]
        cls_voted: Optional[bool] = (sum(cls_vals) > (len(cls_vals) / 2.0)) if cls_vals else None
        rec_out: Dict[str, Any] = {
            "sample_id": sid,
            "sample_fg_dice": (sum(dice_vals) / float(len(dice_vals))) if dice_vals else None,
            "cls_correct": cls_voted,
        }
        fg_flags = [
            bool(by_seed[s][sid]["has_fg_gt"])
            for s in loaded_seeds
            if "has_fg_gt" in by_seed[s][sid] and by_seed[s][sid]["has_fg_gt"] is not None
        ]
        if fg_flags:
            rec_out["has_fg_gt"] = any(fg_flags)
        merged.append(rec_out)
    return merged


def aggregate_outputs(
    outputs_dir: Path,
    save_dir: Path,
    seeds_filter: Optional[Sequence[int]] = (42, 3407, 2026),
    reference_method: Optional[str] = None,
    min_seeds: int = 1,
) -> Dict[str, Any]:
    """Scan test_summary.json / seg_postproc_summary.json files and export JSON, CSV, MD, LaTeX & E4/E6 tables."""
    out_root = Path(outputs_dir).resolve()
    save_root = Path(save_dir).resolve()
    save_root.mkdir(parents=True, exist_ok=True)

    seed_set = set(int(s) for s in seeds_filter) if seeds_filter is not None else None
    summary_files = sorted(out_root.rglob("test_summary.json")) + sorted(out_root.rglob("seg_postproc_summary.json"))

    # Group by (dataset, backbone, experiment_name, tasks_key)
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    for sf in summary_files:
        try:
            with sf.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            continue

        seed = int(payload.get("seed", 42))
        if seed_set is not None and seed not in seed_set:
            continue

        is_postproc = sf.name == "seg_postproc_summary.json"
        dataset = str(payload.get("dataset", "unknown"))
        backbone = str(payload.get("backbone", "unknown"))
        exp_name = str(payload.get("experiment_name", sf.parent.parent.name))
        tasks = [str(t) for t in payload.get("tasks", [])]
        tasks_key = "+".join(tasks)

        ps_candidate = sf.parent / ("seg_postproc_per_sample.json" if is_postproc else "per_sample_eval.json")

        rec = {
            "path": str(sf),
            "per_sample_path": ps_candidate if ps_candidate.is_file() else None,
            "seed": seed,
            "dataset": dataset,
            "backbone": backbone,
            "experiment_name": exp_name,
            "model_name": "stl_seg_postproc" if is_postproc else str(payload.get("model_name", "dc_mtnet")),
            "adapter_type": "none" if is_postproc else str(payload.get("adapter_type", "foda")),
            "weighting_method": "none" if is_postproc else str(payload.get("weighting_method", "rpw")),
            "rectifier_method": "none" if is_postproc else str(payload.get("rectifier_method", "lcgr")),
            "tasks": tasks,
            "tasks_key": tasks_key,
            "det_eval_backend": payload.get("det_eval_backend"),
            "metrics": _extract_run_metrics(payload),
        }
        key = (dataset, backbone, exp_name, tasks_key)
        groups.setdefault(key, []).append(rec)

    # First pass: summarize each group and collect same-backbone STL references
    group_entries: List[Dict[str, Any]] = []
    # (dataset, backbone) -> {task: mean_primary_score}
    stl_refs: Dict[Tuple[str, str], Dict[str, float]] = {}

    min_s = max(1, int(min_seeds))
    for (dataset, backbone, exp_name, tasks_key), runs in sorted(groups.items()):
        if len(runs) < min_s:
            continue
        runs.sort(key=lambda r: r["seed"])
        agg = summarize_multiseed([r["metrics"] for r in runs])
        tasks = runs[0]["tasks"]
        backends = sorted({str(r["det_eval_backend"]) for r in runs if r["det_eval_backend"] is not None})
        per_sample_paths = {r["seed"]: r["per_sample_path"] for r in runs if r["per_sample_path"] is not None}

        entry = {
            "dataset": dataset,
            "backbone": backbone,
            "experiment_name": exp_name,
            "model_name": runs[0]["model_name"],
            "adapter_type": runs[0]["adapter_type"],
            "weighting_method": runs[0]["weighting_method"],
            "rectifier_method": runs[0]["rectifier_method"],
            "tasks": tasks,
            "tasks_key": tasks_key,
            "seeds": [r["seed"] for r in runs],
            "num_seeds": len(runs),
            "det_eval_backends": backends,
            "aggregated": agg,
            "per_seed_composite": {r["seed"]: float(r["metrics"]["composite_score"]) for r in runs},
            "_per_sample_paths": per_sample_paths,
            "delta_m_pct": None,
            "significance_vs_ref": None,
            "sample_significance_vs_ref": None,
        }
        group_entries.append(entry)

        # Register same-backbone STL primary metric reference for Delta_m
        if len(tasks) == 1:
            t = tasks[0]
            t_scores = [extract_primary_task_scores(r["metrics"], [t])[t] for r in runs]
            mean_t = float(sum(t_scores) / max(len(t_scores), 1))
            stl_refs.setdefault((dataset, backbone), {})
            # Prefer highest/canonical STL reference if multiple exist
            prev = stl_refs[(dataset, backbone)].get(t, -1.0)
            if mean_t > prev:
                stl_refs[(dataset, backbone)][t] = mean_t

    # Second pass: compute Delta_m relative to same-backbone STL & paired significance tests
    by_ds_bb: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for e in group_entries:
        by_ds_bb.setdefault((e["dataset"], e["backbone"]), []).append(e)

    for (dataset, backbone), entries in by_ds_bb.items():
        ref_stl = stl_refs.get((dataset, backbone), {})
        for e in entries:
            tasks = e["tasks"]
            # Do not mix few-shot experiments with 100%-data STL baselines in Delta_m
            if (
                len(tasks) >= 2
                and not _is_fewshot_experiment(e["experiment_name"])
                and all(t in ref_stl and abs(ref_stl[t]) > 1e-12 for t in tasks)
            ):
                mtl_means: Dict[str, float] = {}
                for t in tasks:
                    if t == "cls":
                        mtl_means[t] = e["aggregated"].get("cls.macro_f1", {}).get("mean", 0.0)
                    elif t == "seg":
                        mtl_means[t] = e["aggregated"].get(
                            "seg.fg_iou", e["aggregated"].get("seg.mIoU", {})
                        ).get("mean", 0.0)
                    elif t == "det":
                        mtl_means[t] = e["aggregated"].get("det.mAP50", {}).get("mean", 0.0)
                e["delta_m_pct"] = compute_delta_m(mtl_means, ref_stl, tasks)

        # Identify reference method for paired t-test & Wilcoxon within (dataset, backbone)
        ref_entry: Optional[Dict[str, Any]] = None
        if reference_method:
            for e in entries:
                if e["experiment_name"] == reference_method or reference_method in e["experiment_name"]:
                    ref_entry = e
                    break
        if ref_entry is None:
            # Default: prefer main full-data E1 DC-MTNet (foda + lcgr) with most seeds (>=2) before composite tie-break
            cands = [
                e
                for e in entries
                if len(e["tasks"]) >= 2
                and not _is_fewshot_experiment(e["experiment_name"])
                and e["model_name"] == "dc_mtnet"
                and e["adapter_type"] == "foda"
                and e["rectifier_method"] == "lcgr"
            ]
            if cands:
                ref_entry = max(
                    cands,
                    key=lambda x: (
                        1 if x["num_seeds"] >= 2 else 0,
                        1 if x["experiment_name"].startswith("e1_") and "dc_mtnet" in x["experiment_name"] else 0,
                        x["num_seeds"],
                        x["aggregated"].get("composite_score", {}).get("mean", -1.0),
                    ),
                )

        if ref_entry is not None:
            ref_seeds = ref_entry["per_seed_composite"]
            ref_ps_paths = ref_entry["_per_sample_paths"]
            ref_tasks_key = ref_entry["tasks_key"]
            ref_is_fewshot = _is_fewshot_experiment(ref_entry["experiment_name"])
            for e in entries:
                if e is ref_entry:
                    e["significance_vs_ref"] = {"is_reference": True}
                    e["sample_significance_vs_ref"] = {"is_reference": True}
                    continue
                # Restrict paired significance testing strictly to matched task subsets and full-data runs
                if e["tasks_key"] != ref_tasks_key or ref_is_fewshot or _is_fewshot_experiment(e["experiment_name"]):
                    continue
                common_seeds = sorted(set(ref_seeds.keys()) & set(e["per_seed_composite"].keys()))
                # Seed-level paired t-test only (3-seed Wilcoxon is statistically invalid and deprecated)
                if len(common_seeds) >= 2:
                    vals_ref = [ref_seeds[s] for s in common_seeds]
                    vals_other = [e["per_seed_composite"][s] for s in common_seeds]
                    sig_raw = paired_significance_test(vals_ref, vals_other)
                    e["significance_vs_ref"] = {
                        "n": sig_raw["n"],
                        "mean_a": sig_raw["mean_a"],
                        "mean_b": sig_raw["mean_b"],
                        "mean_diff": sig_raw["mean_diff"],
                        "t_stat": sig_raw["t_stat"],
                        "p_ttest": sig_raw["p_ttest"],
                        "sig_ttest": sig_raw["sig_ttest"],
                        "sig_ttest_dir": _format_directional_sig(
                            sig_raw.get("sig_ttest", ""), float(sig_raw["mean_diff"])
                        ),
                        "reference_experiment": ref_entry["experiment_name"],
                        "matched_seeds": common_seeds,
                    }

                # Sample-level paired Wilcoxon (fg-Dice), McNemar (cls), and 1,000x Bootstrap 95% CI
                ps_common_seeds = sorted(set(ref_ps_paths.keys()) & set(e["_per_sample_paths"].keys()))
                if ps_common_seeds:
                    ref_merged = _load_merged_per_sample(ref_ps_paths, ps_common_seeds)
                    oth_merged = _load_merged_per_sample(e["_per_sample_paths"], ps_common_seeds)
                    if len(ref_merged) >= 2 and len(oth_merged) >= 2:
                        s_sig = compute_sample_level_significance(
                            ref_merged, oth_merged, n_bootstrap=1000, seed=42
                        )
                        s_sig["reference_experiment"] = ref_entry["experiment_name"]
                        s_sig["matched_seeds"] = ps_common_seeds
                        e["sample_significance_vs_ref"] = s_sig

    # Strip internal path objects before JSON serialization
    for e in group_entries:
        e.pop("_per_sample_paths", None)

    # Aggregate E4 (Industrial-C) and E6 (Efficiency Profiling) artifacts
    e4_entries, e4_csv_path, e4_md_path = _aggregate_e4_industrial_c(
        out_root, save_root, seed_set, min_seeds=min_s
    )
    e6_profiles, e6_csv_path, e6_md_path = _aggregate_e6_efficiency(out_root, save_root)

    # 1. Save full structured JSON
    json_path = save_root / "aggregated_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "groups": group_entries,
                "stl_references": {f"{k[0]}|{k[1]}": v for k, v in stl_refs.items()},
                "e4_industrial_c": e4_entries,
                "e6_efficiency": e6_profiles,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 2. Save flat CSV (multi-seed Mean +- Std + sample-level Wilcoxon / McNemar / Bootstrap 95% CI)
    csv_path = save_root / "aggregated_summary.csv"
    csv_headers = [
        "dataset",
        "backbone",
        "experiment_name",
        "tasks",
        "num_seeds",
        "det_eval_backends",
        *[label for _, label in REPORT_FIELDS],
        "Delta_m (%)",
        "p_ttest_vs_ref",
        "sig",
        "sample_n",
        "dice_diff_95ci",
        "p_wilcoxon_dice",
        "sig_wilcoxon_dice",
        "p_mcnemar_cls",
        "sig_mcnemar_cls",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)
        for e in group_entries:
            agg = e["aggregated"]
            sig = e.get("significance_vs_ref") or {}
            s_sig = e.get("sample_significance_vs_ref") or {}
            s_dice = s_sig.get("seg_fg_dice") or {}
            s_cls = s_sig.get("cls_correct") or {}
            row = [
                e["dataset"],
                e["backbone"],
                e["experiment_name"],
                e["tasks_key"],
                e["num_seeds"],
                ";".join(e["det_eval_backends"]),
            ]
            for key, _ in REPORT_FIELDS:
                row.append(agg[key]["formatted"] if key in agg else "-")
            row.append(f"{e['delta_m_pct']:+.2f}" if e["delta_m_pct"] is not None else "-")
            row.append(f"{sig['p_ttest']:.4f}" if "p_ttest" in sig else "-")
            row.append(sig.get("sig_ttest_dir", sig.get("sig_ttest", "")) if not sig.get("is_reference") else "REF")
            if s_sig.get("is_reference"):
                row.extend(["REF", "REF", "REF", "REF", "REF", "REF"])
            else:
                row.append(str(s_sig["n_matched_samples"]) if "n_matched_samples" in s_sig else "-")
                row.append(
                    s_dice["bootstrap_95ci"]["formatted"] if "bootstrap_95ci" in s_dice else "-"
                )
                row.append(f"{s_dice['p_wilcoxon']:.4g}" if "p_wilcoxon" in s_dice else "-")
                row.append(s_dice.get("sig_dir", ""))
                row.append(f"{s_cls['p_mcnemar']:.4g}" if "p_mcnemar" in s_cls else "-")
                row.append(s_cls.get("sig_dir", ""))
            writer.writerow(row)

    # 3. Save Markdown table
    md_path = save_root / "paper_table.md"
    md_cols = [
        "Dataset",
        "Backbone",
        "Experiment",
        "Tasks",
        "Seeds",
        "Cls Macro-F1",
        "Seg fg-IoU",
        "Seg mIoU",
        "Det mAP@50",
        "Composite",
        "Delta_m (%)",
        "Dice 95% CI",
        "Wilcoxon(Dice)",
        "McNemar(Cls)",
    ]
    md_lines = [
        "# DC-MTNet Multi-Seed Experimental Summary",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join(["---"] * len(md_cols)) + " |",
    ]
    for e in group_entries:
        agg = e["aggregated"]
        s_sig = e.get("sample_significance_vs_ref") or {}
        s_dice = s_sig.get("seg_fg_dice") or {}
        s_cls = s_sig.get("cls_correct") or {}
        dm_str = f"{e['delta_m_pct']:+.2f}%" if e["delta_m_pct"] is not None else "-"
        if s_sig.get("is_reference"):
            ci_str, wil_str, mcn_str = "REF", "REF", "REF"
        else:
            ci_str = s_dice["bootstrap_95ci"]["formatted"] if "bootstrap_95ci" in s_dice else "-"
            wil_str = (
                f"{s_dice['p_wilcoxon']:.4g} {s_dice.get('sig_dir', '')}".strip()
                if "p_wilcoxon" in s_dice
                else "-"
            )
            mcn_str = (
                f"{s_cls['p_mcnemar']:.4g} {s_cls.get('sig_dir', '')}".strip()
                if "p_mcnemar" in s_cls
                else "-"
            )
        vals = [
            e["dataset"],
            e["backbone"],
            e["experiment_name"],
            e["tasks_key"],
            str(e["num_seeds"]),
            agg["cls.macro_f1"]["formatted"] if "cls.macro_f1" in agg else "-",
            agg["seg.fg_iou"]["formatted"] if "seg.fg_iou" in agg else "-",
            agg["seg.mIoU"]["formatted"] if "seg.mIoU" in agg else "-",
            agg["det.mAP50"]["formatted"] if "det.mAP50" in agg else "-",
            agg["composite_score"]["formatted"] if "composite_score" in agg else "-",
            dm_str,
            ci_str,
            wil_str,
            mcn_str,
        ]
        md_lines.append("| " + " | ".join(vals) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. Save booktabs LaTeX table
    tex_path = save_root / "paper_table.tex"
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-seed quantitative comparison (Mean $\pm$ Std, $\Delta_m$ relative to same-backbone STL; significance stars from sample-level paired Wilcoxon on fg-Dice / McNemar on Cls).}",
        r"\begin{tabular}{llllcccccc}",
        r"\toprule",
        r"Dataset & Backbone & Method & Tasks & Cls F1 & Seg fg-IoU & Seg mIoU & Det mAP@50 & Comp. & $\Delta_m$ (\%) \\",
        r"\midrule",
    ]
    for e in group_entries:
        agg = e["aggregated"]
        sig = e.get("significance_vs_ref") or {}
        s_sig = e.get("sample_significance_vs_ref") or {}
        star = ""
        if s_sig.get("is_reference") or sig.get("is_reference"):
            sig_dir = ""
        elif s_sig:
            if "seg" in e["tasks"] and isinstance(s_sig.get("seg_fg_dice"), dict):
                sig_dir = str(s_sig["seg_fg_dice"].get("sig_dir", ""))
            elif isinstance(s_sig.get("cls_correct"), dict):
                sig_dir = str(s_sig["cls_correct"].get("sig_dir", ""))
            else:
                sig_dir = str(sig.get("sig_ttest_dir", sig.get("sig_ttest", "")))
        else:
            sig_dir = str(sig.get("sig_ttest_dir", sig.get("sig_ttest", "")))
        if sig_dir:
            star = f"$^{{{sig_dir}}}$"

        def _fmt(k: str) -> str:
            if k not in agg:
                return "--"
            return f"{agg[k]['mean'] * 100.0:.2f} $\\pm$ {agg[k]['std'] * 100.0:.2f}"

        dm_tex = f"{e['delta_m_pct']:+.2f}" if e["delta_m_pct"] is not None else "--"
        tex_lines.append(
            " & ".join(
                [
                    _escape_latex(e["dataset"]),
                    _escape_latex(e["backbone"]),
                    _escape_latex(e["experiment_name"]) + star,
                    _escape_latex(e["tasks_key"]),
                    _fmt("cls.macro_f1"),
                    _fmt("seg.fg_iou"),
                    _fmt("seg.mIoU"),
                    _fmt("det.mAP50"),
                    _fmt("composite_score"),
                    dm_tex,
                ]
            )
            + r" \\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(
        f"[aggregate] Aggregated {len(group_entries)} experiment groups ({len(summary_files)} runs), "
        f"{len(e4_entries)} E4 groups, {len(e6_profiles)} E6 profiles -> {save_root}"
    )
    return {
        "num_groups": len(group_entries),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "tex_path": str(tex_path),
        "e4_csv_path": str(e4_csv_path),
        "e4_md_path": str(e4_md_path),
        "e6_csv_path": str(e6_csv_path),
        "e6_md_path": str(e6_md_path),
        "groups": group_entries,
        "e4_groups": e4_entries,
        "e6_profiles": e6_profiles,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed DC-MTNet results into CSV/MD/LaTeX.")
    parser.add_argument("--outputs-dir", type=str, default="outputs", help="Root outputs directory to scan.")
    parser.add_argument("--save-dir", type=str, default="outputs/summary", help="Output directory for summary tables.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 3407, 2026],
        help="Seeds to include (default: 42 3407 2026).",
    )
    parser.add_argument("--all-seeds", action="store_true", help="Include all seeds found regardless of --seeds.")
    parser.add_argument(
        "--reference-method",
        type=str,
        default=None,
        help="Optional experiment name to use as reference for paired significance tests.",
    )
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=1,
        help="Minimum number of completed seeds required to include an experiment group (default: 1).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    seeds_filter = None if args.all_seeds else args.seeds
    aggregate_outputs(
        outputs_dir=Path(args.outputs_dir),
        save_dir=Path(args.save_dir),
        seeds_filter=seeds_filter,
        reference_method=args.reference_method,
        min_seeds=args.min_seeds,
    )


if __name__ == "__main__":
    main()
