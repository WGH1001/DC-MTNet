# -*- coding: utf-8 -*-
"""Composite best.pth scoring, Delta_m multi-task gain, multi-seed aggregation, and paired statistical tests."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

# Canonical primary validation metric per task used for best.pth selection & Delta_m
# Seg defaults to foreground fg_iou (excluding background) to prevent ~99% background
# pixels on KolektorSDD2 / Severstal from masking foreground defect degradation.
PRIMARY_TASK_METRICS: Dict[str, Tuple[str, str]] = {
    "cls": ("cls", "macro_f1"),
    "seg": ("seg", "fg_iou"),
    "det": ("det", "mAP50"),
}


def extract_primary_task_scores(
    metrics: Dict[str, Any],
    tasks: Sequence[str],
) -> Dict[str, float]:
    """Extract canonical primary scalar score in [0, 1] for each active task."""
    scores: Dict[str, float] = {}
    for t in tasks:
        t_key = t.strip().lower()
        section, field = PRIMARY_TASK_METRICS[t_key]
        sec_dict = metrics.get(section, {})
        if t_key == "seg" and field not in sec_dict:
            val = sec_dict.get("fg_mIoU", sec_dict.get("mIoU", 0.0))
        else:
            val = sec_dict.get(field, 0.0)
        scores[t_key] = float(val) if math.isfinite(float(val)) else 0.0
    return scores


def compute_composite_score(
    metrics: Dict[str, Any],
    tasks: Sequence[str],
) -> float:
    """Explicit deterministic composite validation score for best.pth selection.

    Defined as the unweighted arithmetic mean of canonical primary metrics over active tasks:
      - cls: macro_f1
      - seg: fg_iou (foreground-only IoU, avoiding ~99% background inflation)
      - det: mAP50
    For single-task runs (STL), reduces exactly to that task's primary metric.
    """
    primary = extract_primary_task_scores(metrics, tasks)
    if not primary:
        return 0.0
    return float(sum(primary.values()) / float(len(primary)))


def compute_delta_m(
    mtl_metrics: Dict[str, float],
    stl_metrics: Dict[str, float],
    tasks: Sequence[str],
    higher_is_better: Optional[Dict[str, bool]] = None,
) -> float:
    """Compute Multi-Task Performance Gain Delta_m (%) over single-task baselines (Maninis et al.).

    Delta_m = (1 / |T|) * sum_t (-1)^(1 - h_t) * ((M_MTL,t - M_STL,t) / M_STL,t) * 100
    """
    hib = higher_is_better or {t: True for t in tasks}
    gains: List[float] = []
    for t in tasks:
        m_mtl = float(mtl_metrics[t])
        m_stl = float(stl_metrics[t])
        if abs(m_stl) < 1e-12:
            raise ValueError(f"STL reference metric for task '{t}' is zero; cannot compute Delta_m.")
        sign = 1.0 if hib.get(t, True) else -1.0
        gains.append(sign * ((m_mtl - m_stl) / m_stl) * 100.0)
    return float(sum(gains) / max(len(gains), 1))


def _flatten_numeric(d: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_numeric(v, prefix=key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[key] = float(v)
    return out


def summarize_multiseed(seed_summaries: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Aggregate multiple seed result dicts into Mean, Std (ddof=1 if n>1), and 'mean ± std'."""
    if not seed_summaries:
        return {}
    flat_list = [_flatten_numeric(s) for s in seed_summaries]
    all_keys = sorted({k for f in flat_list for k in f})
    summary: Dict[str, Dict[str, Any]] = {}
    for k in all_keys:
        vals = [f[k] for f in flat_list if k in f]
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        summary[k] = {
            "mean": mean,
            "std": std,
            "n": int(arr.size),
            "formatted": f"{mean:.4f} ± {std:.4f}",
            "values": [float(x) for x in vals],
        }
    return summary


def _sig_stars(p_val: float) -> str:
    if not math.isfinite(p_val):
        return ""
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def paired_significance_test(
    method_a: Sequence[float],
    method_b: Sequence[float],
) -> Dict[str, Any]:
    """Run paired two-sided Student's t-test and Wilcoxon signed-rank test on matched seeds/samples."""
    a = np.asarray(method_a, dtype=np.float64)
    b = np.asarray(method_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("method_a and method_b must be 1D sequences of identical length >= 2.")

    diffs = a - b
    mean_diff = float(diffs.mean())

    if np.allclose(diffs, 0.0):
        return {
            "n": int(a.size),
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "mean_diff": 0.0,
            "t_stat": 0.0,
            "p_ttest": 1.0,
            "sig_ttest": "",
            "w_stat": 0.0,
            "p_wilcoxon": 1.0,
            "sig_wilcoxon": "",
        }

    if float(np.std(diffs)) < 1e-12:
        t_stat = float("inf") if mean_diff > 0 else float("-inf")
        p_ttest = 0.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic) if math.isfinite(float(t_res.statistic)) else 0.0
        p_ttest = float(t_res.pvalue) if math.isfinite(float(t_res.pvalue)) else 1.0

    try:
        w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        p_wilcoxon = float(w_res.pvalue)
    except ValueError:
        w_stat = float("nan")
        p_wilcoxon = float("nan")

    return {
        "n": int(a.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "sig_ttest": _sig_stars(p_ttest),
        "w_stat": w_stat,
        "p_wilcoxon": p_wilcoxon,
        "sig_wilcoxon": _sig_stars(p_wilcoxon),
    }


def _directional_stars(stars: str, diff: float) -> str:
    if not stars:
        return ""
    sign = "+" if diff > 0 else ("-" if diff < 0 else "")
    return f"{sign}{stars}"


def paired_sample_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
) -> Dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test on per-sample continuous scores (e.g., fg-Dice)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("vals_a and vals_b must be 1D sequences of identical length >= 2.")

    diffs = a - b
    mean_diff = float(diffs.mean())
    if np.allclose(diffs, 0.0):
        return {
            "n": int(a.size),
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "mean_diff": 0.0,
            "w_stat": 0.0,
            "p_wilcoxon": 1.0,
            "sig": "",
            "sig_dir": "",
        }

    try:
        w_res = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        p_val = float(w_res.pvalue)
    except ValueError:
        w_stat = float("nan")
        p_val = 1.0

    stars = _sig_stars(p_val)
    return {
        "n": int(a.size),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "w_stat": w_stat,
        "p_wilcoxon": p_val,
        "sig": stars,
        "sig_dir": _directional_stars(stars, mean_diff),
    }


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> Dict[str, Any]:
    """Paired McNemar test on per-sample classification correctness (exact binomial for <25 discordants)."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1 or a.size < 1:
        raise ValueError("correct_a and correct_b must be 1D boolean sequences of identical length >= 1.")

    n10 = int(np.sum(a & ~b))  # A right, B wrong
    n01 = int(np.sum(~a & b))  # A wrong, B right
    n_disc = n10 + n01
    acc_a = float(a.mean())
    acc_b = float(b.mean())
    acc_diff = acc_a - acc_b

    if n_disc == 0:
        p_val = 1.0
        method = "exact_binomial"
    elif n_disc < 25:
        p_val = float(stats.binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        chi2_stat = ((abs(n10 - n01) - 1.0) ** 2) / float(n_disc)
        p_val = float(stats.chi2.sf(chi2_stat, df=1))
        method = "chi2_cc"

    stars = _sig_stars(p_val)
    return {
        "n": int(a.size),
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_diff": acc_diff,
        "n10": n10,
        "n01": n01,
        "p_mcnemar": p_val,
        "sig": stars,
        "sig_dir": _directional_stars(stars, float(n10 - n01)),
        "method": method,
    }


def bootstrap_paired_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired non-parametric bootstrap confidence interval for mean(vals_a - vals_b)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("vals_a and vals_b must be 1D sequences of identical length >= 2.")

    diffs = a - b
    n = int(diffs.size)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = diffs[idx].mean(axis=1)

    alpha = 0.5 * (1.0 - float(ci))
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    mean_diff = float(diffs.mean())
    significant = bool(ci_low > 0.0 or ci_high < 0.0)
    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci),
        "n_resamples": int(n_resamples),
        "significant": significant,
        "formatted": f"{mean_diff:+.4f} [{ci_low:+.4f}, {ci_high:+.4f}]",
    }


def compute_sample_level_significance(
    ref_records: Sequence[Dict[str, Any]],
    other_records: Sequence[Dict[str, Any]],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Align per-sample evaluation records by sample_id and run Wilcoxon (fg-Dice), McNemar (Cls) & Bootstrap CI."""
    ref_map = {str(r["sample_id"]): r for r in ref_records if "sample_id" in r}
    oth_map = {str(r["sample_id"]): r for r in other_records if "sample_id" in r}
    common_ids = sorted(set(ref_map.keys()) & set(oth_map.keys()))

    out: Dict[str, Any] = {
        "n_matched_samples": len(common_ids),
        "seg_fg_dice": None,
        "cls_correct": None,
    }
    if len(common_ids) < 2:
        return out

    # 1) Segmentation per-image fg-Dice: paired Wilcoxon + Bootstrap 95% CI
    #    Strictly exclude defect-free normal images when `has_fg_gt` is recorded and skip None values
    dice_ref: List[float] = []
    dice_oth: List[float] = []
    for sid in common_ids:
        r_rec = ref_map[sid]
        o_rec = oth_map[sid]
        if "has_fg_gt" in r_rec or "has_fg_gt" in o_rec:
            if not (bool(r_rec.get("has_fg_gt", False)) and bool(o_rec.get("has_fg_gt", False))):
                continue
        v_r = r_rec.get("sample_fg_dice")
        v_o = o_rec.get("sample_fg_dice")
        if (
            v_r is not None
            and v_o is not None
            and isinstance(v_r, (int, float))
            and isinstance(v_o, (int, float))
            and math.isfinite(float(v_r))
            and math.isfinite(float(v_o))
        ):
            dice_ref.append(float(v_r))
            dice_oth.append(float(v_o))

    if len(dice_ref) >= 2:
        wil = paired_sample_wilcoxon(dice_ref, dice_oth)
        boot = bootstrap_paired_ci(dice_ref, dice_oth, n_resamples=n_bootstrap, ci=0.95, seed=seed)
        out["seg_fg_dice"] = {
            **wil,
            "bootstrap_95ci": boot,
        }

    # 2) Classification per-image correctness: McNemar + Bootstrap 95% CI
    cls_ref: List[bool] = []
    cls_oth: List[bool] = []
    for sid in common_ids:
        c_r = ref_map[sid].get("cls_correct")
        c_o = oth_map[sid].get("cls_correct")
        if c_r is not None and c_o is not None:
            cls_ref.append(bool(c_r))
            cls_oth.append(bool(c_o))

    if len(cls_ref) >= 2:
        mcn = mcnemar_test(cls_ref, cls_oth)
        boot_cls = bootstrap_paired_ci(
            [1.0 if x else 0.0 for x in cls_ref],
            [1.0 if x else 0.0 for x in cls_oth],
            n_resamples=n_bootstrap,
            ci=0.95,
            seed=seed,
        )
        out["cls_correct"] = {
            **mcn,
            "bootstrap_95ci": boot_cls,
        }

    return out
