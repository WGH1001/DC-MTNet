# -*- coding: utf-8 -*-
"""Mechanism Diagnostics Engine (E3 / E7): Stage 1-4 grad conflict curves, CKA, 6-panel vis, Failure Cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.datasets import IMAGENET_MEAN, IMAGENET_STD
from models.backbones.base import STAGE_NAMES


def compute_linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Centered Kernel Alignment (Linear CKA, Kornblith et al., ICML 2019) in [0, 1]."""
    x_f = np.asarray(x, dtype=np.float64)
    y_f = np.asarray(y, dtype=np.float64)
    if x_f.ndim != 2 or y_f.ndim != 2 or x_f.shape[0] != y_f.shape[0] or x_f.shape[0] < 2:
        return 0.0
    x_c = x_f - x_f.mean(axis=0, keepdims=True)
    y_c = y_f - y_f.mean(axis=0, keepdims=True)
    # Linear CKA is strictly scale-invariant; pre-normalize by Frobenius norm to prevent ||X||^4 underflow/overflow
    sx = float(np.linalg.norm(x_c, ord="fro"))
    sy = float(np.linalg.norm(y_c, ord="fro"))
    if sx <= eps or sy <= eps:
        return 0.0
    x_c = x_c / sx
    y_c = y_c / sy
    cross = x_c.T @ y_c
    num = float(np.sum(cross * cross))
    norm_x = float(np.linalg.norm(x_c.T @ x_c, ord="fro"))
    norm_y = float(np.linalg.norm(y_c.T @ y_c, ord="fro"))
    denom = norm_x * norm_y
    if denom <= eps:
        return 0.0
    return float(max(0.0, min(1.0, num / denom)))


def _denorm_rgb(img_chw: torch.Tensor) -> np.ndarray:
    arr = img_chw.detach().float().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _overlay_mask_and_boxes(
    img_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
    boxes: Optional[np.ndarray] = None,
    scores: Optional[np.ndarray] = None,
    score_thresh: float = 0.25,
) -> np.ndarray:
    canvas = img_rgb.copy()
    palette = [
        (0, 0, 0),
        (255, 70, 70),
        (70, 220, 70),
        (70, 140, 255),
        (255, 200, 50),
        (220, 70, 255),
        (60, 230, 230),
    ]
    if mask is not None:
        m_int = mask.astype(np.int64)
        color_mask = np.zeros_like(canvas)
        for cls_id in np.unique(m_int):
            if cls_id <= 0:
                continue
            color = palette[int(cls_id) % len(palette)]
            color_mask[m_int == cls_id] = color
        fg = m_int > 0
        if bool(fg.any()):
            canvas[fg] = (0.55 * canvas[fg] + 0.45 * color_mask[fg]).astype(np.uint8)

    if boxes is not None and len(boxes) > 0:
        for idx, box in enumerate(boxes):
            if scores is not None and float(scores[idx]) < score_thresh:
                continue
            x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 0), 2)
    return canvas


def _compute_cls_gradcam(
    model: nn.Module,
    image_1chw: torch.Tensor,
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Native PyTorch Grad-CAM on cls branch Stage 4 feature map (backbone-agnostic)."""
    if "cls" not in getattr(model, "heads", {}):
        return np.zeros(target_hw, dtype=np.float32)

    was_training = model.training
    model.eval()
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_module: nn.Module, inputs: Tuple[Any, ...]) -> None:
        feats = inputs[0]
        if isinstance(feats, (list, tuple)) and len(feats) >= 4:
            f4 = feats[3]
            if f4.requires_grad:
                f4.retain_grad()
            captured["f4"] = f4

    handle = model.heads["cls"].register_forward_pre_hook(_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = image_1chw.detach().clone().requires_grad_(True)
        out = model(x, return_diagnostics=False)
        logits = out["cls"]
        if logits.shape[1] == 1:
            score = logits[0, 0]
        else:
            cls_idx = int(logits[0].argmax().item())
            score = logits[0, cls_idx]
        score.backward()

        f4 = captured.get("f4")
        if f4 is None or f4.grad is None:
            return np.zeros(target_hw, dtype=np.float32)
        weights = f4.grad.detach().float().mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * f4.detach().float()).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.cpu().numpy()
        c_max = float(cam_np.max())
        if c_max > 1e-8:
            cam_np = cam_np / c_max
        return cam_np.astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()


class DiagnosticsEngine:
    """Generates quantitative mechanism metrics & publication-ready diagnostic visual artifacts."""

    @staticmethod
    def plot_grad_conflict_curves(
        method_logs: Dict[str, Union[str, Path, List[Dict[str, float]]]],
        save_path: Union[str, Path],
    ) -> Path:
        """Plot Stage 1-4 pairwise gradient cosine similarity & conflict rate curves across methods."""
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)

        parsed: Dict[str, List[Dict[str, float]]] = {}
        for m_name, src in method_logs.items():
            if isinstance(src, (str, Path)):
                rows: List[Dict[str, float]] = []
                with Path(src).open("r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        rows.append({k: float(v) for k, v in row.items() if v != ""})
                parsed[m_name] = rows
            else:
                parsed[m_name] = list(src)

        fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), dpi=150)
        for s_idx, st in enumerate(STAGE_NAMES):
            ax_cos = axes[0, s_idx]
            ax_rate = axes[1, s_idx]
            for m_name, rows in parsed.items():
                if not rows:
                    continue
                epochs = [r.get("epoch", idx + 1) for idx, r in enumerate(rows)]
                cos_vals = []
                rate_vals = []
                for r in rows:
                    c_keys = [k for k in r if k.startswith(f"cos_{st}_")]
                    r_keys = [k for k in r if k.startswith(f"conflict_{st}_")]
                    cos_vals.append(float(np.mean([r[k] for k in c_keys])) if c_keys else 0.0)
                    rate_vals.append(float(np.mean([r[k] for k in r_keys])) if r_keys else 0.0)
                ax_cos.plot(epochs, cos_vals, marker="o", markersize=3, label=m_name)
                ax_rate.plot(epochs, rate_vals, marker="s", markersize=3, label=m_name)

            ax_cos.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
            ax_cos.set_title(f"{st.upper()} Mean Grad Cosine")
            ax_cos.set_ylim(-1.0, 1.0)
            ax_cos.grid(alpha=0.3)
            if s_idx == 0:
                ax_cos.set_ylabel("Cosine Similarity")
                ax_cos.legend(fontsize=8)

            ax_rate.set_title(f"{st.upper()} Conflict Rate (cos < 0)")
            ax_rate.set_xlabel("Epoch")
            ax_rate.set_ylim(-0.05, 1.05)
            ax_rate.grid(alpha=0.3)
            if s_idx == 0:
                ax_rate.set_ylabel("Conflict Ratio")

        fig.tight_layout()
        fig.savefig(save_p, bbox_inches="tight")
        plt.close(fig)
        return save_p

    @staticmethod
    @torch.no_grad()
    def extract_and_plot_cka_matrices(
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        save_dir: Union[str, Path],
        max_batches: int = 16,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
    ) -> Dict[str, Any]:
        """Extract Stage 1-4 head-input task features (task_output_feats) and compute 3x3 linear CKA matrices.

        Main figure and `stages` strictly measure final features sent into task heads (F_hat_t = F + Delta_t)
        for apples-to-apples comparison with Hard-Sharing. When adapter residuals (`adapter_deltas`) are present,
        also writes `delta_stages` into `cka_summary.json` as auxiliary decoupling evidence.
        """
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        was_training = model.training
        model.eval().to(device)

        tasks: List[str] = list(getattr(model, "tasks", []))
        feats_buf: Dict[int, Dict[str, List[np.ndarray]]] = {
            s: {t: [] for t in tasks} for s in range(4)
        }
        delta_buf: Dict[int, Dict[str, List[np.ndarray]]] = {
            s: {t: [] for t in tasks} for s in range(4)
        }
        has_deltas = False
        amp_enabled = bool(use_amp) and device.type == "cuda"

        for b_idx, batch in enumerate(dataloader):
            if b_idx >= max_batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                out = model(images, return_diagnostics=True)
            diag = out.get("diagnostics") or {}
            primary_feats = diag.get("task_output_feats") or diag.get("decoupled_low_rank")
            if primary_feats:
                for t in tasks:
                    if t not in primary_feats:
                        continue
                    for s in range(min(4, len(primary_feats[t]))):
                        # GAP (B, C, H, W) -> (B, C)
                        vec = primary_feats[t][s].float().mean(dim=(2, 3)).cpu().numpy()
                        feats_buf[s][t].append(vec)

            deltas = diag.get("adapter_deltas")
            if deltas:
                has_deltas = True
                for t in tasks:
                    if t not in deltas:
                        continue
                    for s in range(min(4, len(deltas[t]))):
                        vec_d = deltas[t][s].float().mean(dim=(2, 3)).cpu().numpy()
                        delta_buf[s][t].append(vec_d)

        def _compute_stage_cka(buf: Dict[int, Dict[str, List[np.ndarray]]], s_idx: int) -> np.ndarray:
            mat = np.eye(len(tasks), dtype=np.float64)
            stacked = {
                t: (np.concatenate(buf[s_idx][t], axis=0) if buf[s_idx][t] else None)
                for t in tasks
            }
            for i, ti in enumerate(tasks):
                for j, tj in enumerate(tasks):
                    if i == j:
                        mat[i, j] = 1.0
                    elif j > i and stacked[ti] is not None and stacked[tj] is not None:
                        val = compute_linear_cka(stacked[ti], stacked[tj])
                        mat[i, j] = val
                        mat[j, i] = val
            return mat

        cka_summary: Dict[str, Any] = {
            "tasks": tasks,
            "caliber": "task_output_feats",
            "stages": {},
        }
        if has_deltas:
            cka_summary["delta_stages"] = {}

        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=150)

        for s_idx, st in enumerate(STAGE_NAMES):
            mat = _compute_stage_cka(feats_buf, s_idx)
            cka_summary["stages"][st] = mat.tolist()
            if has_deltas:
                cka_summary["delta_stages"][st] = _compute_stage_cka(delta_buf, s_idx).tolist()

            ax = axes[s_idx]
            im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_xticks(range(len(tasks)))
            ax.set_yticks(range(len(tasks)))
            ax.set_xticklabels(tasks)
            ax.set_yticklabels(tasks)
            ax.set_title(f"{st.upper()} CKA")
            for i in range(len(tasks)):
                for j in range(len(tasks)):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9)
            if s_idx == 3:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig_path = out_dir / "cka_matrices.png"
        fig.savefig(fig_path, bbox_inches="tight")
        plt.close(fig)

        json_path = out_dir / "cka_summary.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(cka_summary, f, indent=2)

        if was_training:
            model.train()
        return {"cka_summary": cka_summary, "json_path": str(json_path), "figure_path": str(fig_path)}

    @staticmethod
    def generate_six_panel_comparison(
        model: nn.Module,
        batch: Dict[str, Any],
        save_path: Union[str, Path],
        device: torch.device,
        sample_idx: int = 0,
        baseline_model: Optional[nn.Module] = None,
        score_thresh: float = 0.25,
    ) -> Path:
        """Render 6-panel interpretability comparison:
        [Input | GT Mask+Box | Baseline Pred | DC-MTNet Pred | Cls Grad-CAM | Seg Haar High-Freq Energy].
        """
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        model.eval().to(device)

        img_1 = batch["images"][sample_idx : sample_idx + 1].to(device)
        target_hw = (int(img_1.shape[2]), int(img_1.shape[3]))
        img_rgb = _denorm_rgb(img_1[0])

        gt_mask = (
            batch["seg_masks"][sample_idx].detach().cpu().numpy()
            if batch.get("seg_masks") is not None
            else None
        )
        gt_boxes = batch["det_boxes"][sample_idx].detach().cpu().numpy().reshape(-1, 4)

        def _predict_overlay(net: nn.Module) -> Tuple[np.ndarray, Dict[str, Any]]:
            with torch.no_grad():
                out = net(img_1, return_diagnostics=True)
            p_mask = None
            if "seg" in out:
                seg_l = out["seg"]
                if seg_l.shape[1] == 1:
                    p_mask = (torch.sigmoid(seg_l[0, 0].float()) >= 0.5).to(torch.int64).cpu().numpy()
                else:
                    p_mask = seg_l[0].argmax(dim=0).to(torch.int64).cpu().numpy()
            p_boxes, p_scores = None, None
            if "det" in out:
                dec = net.heads["det"].decode_predictions(out["det"], img_hw=target_hw, conf_thresh=0.05)[0]
                p_boxes = dec["boxes"].cpu().numpy().reshape(-1, 4)
                p_scores = dec["scores"].cpu().numpy().reshape(-1)
            return _overlay_mask_and_boxes(img_rgb, p_mask, p_boxes, p_scores, score_thresh=score_thresh), out

        dc_vis, dc_out = _predict_overlay(model)
        if baseline_model is not None:
            baseline_model.eval().to(device)
            base_vis, _ = _predict_overlay(baseline_model)
            base_title = "Baseline Pred"
        else:
            base_vis = _overlay_mask_and_boxes(img_rgb, gt_mask, None)
            base_title = "GT Mask Only"

        gt_vis = _overlay_mask_and_boxes(img_rgb, gt_mask, gt_boxes)
        gradcam = _compute_cls_gradcam(model, img_1, target_hw=target_hw)

        # Extract Seg Haar High-Frequency energy map (Stage 1)
        hf_map = np.zeros(target_hw, dtype=np.float32)
        diag = dc_out.get("diagnostics") or {}
        hf_dict = diag.get("haar_high_freq") or {}
        hf_list = hf_dict.get("seg") or hf_dict.get("det") or []
        if hf_list and hf_list[0] is not None:
            energy = torch.linalg.vector_norm(hf_list[0].float(), dim=1, keepdim=True)
            energy_up = F.interpolate(energy, size=target_hw, mode="bilinear", align_corners=False)[0, 0]
            e_np = energy_up.cpu().numpy()
            e_max = float(e_np.max())
            if e_max > 1e-8:
                hf_map = (e_np / e_max).astype(np.float32)

        panels = [
            ("Input Image", img_rgb, None),
            ("GT Mask + Box", gt_vis, None),
            (base_title, base_vis, None),
            ("DC-MTNet Pred", dc_vis, None),
            ("Cls Grad-CAM", gradcam, "jet"),
            ("Seg Haar High-Freq", hf_map, "inferno"),
        ]

        fig, axes = plt.subplots(1, 6, figsize=(18, 3.2), dpi=150)
        for ax, (title, arr, cmap) in zip(axes, panels):
            if cmap is None:
                ax.imshow(arr)
            else:
                ax.imshow(img_rgb)
                ax.imshow(arr, cmap=cmap, alpha=0.55, vmin=0.0, vmax=1.0)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(save_p, bbox_inches="tight")
        plt.close(fig)
        return save_p

    @staticmethod
    def export_failure_cases(
        per_sample_records: Sequence[Dict[str, Any]],
        save_dir: Union[str, Path],
        top_k: int = 20,
    ) -> Dict[str, Any]:
        """Rank worst samples by ascending fg-Dice and descending missed boxes; export JSON + PNGs."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def _safe_dice(rec: Dict[str, Any]) -> float:
            val = rec.get("sample_fg_dice")
            return 1.0 if val is None else float(val)

        ranked = sorted(
            per_sample_records,
            key=lambda r: (_safe_dice(r), -int(r.get("missed_gt_boxes", 0))),
        )[: int(top_k)]

        metadata_list: List[Dict[str, Any]] = []
        saved_images: List[str] = []

        for rank_idx, rec in enumerate(ranked):
            raw_dice = rec.get("sample_fg_dice")
            dice_val = None if raw_dice is None else float(raw_dice)
            meta_entry = {
                "rank": rank_idx + 1,
                "sample_id": rec.get("sample_id", f"idx_{rank_idx}"),
                "image_rel_path": rec.get("image_rel_path", ""),
                "sample_fg_dice": dice_val,
                "missed_gt_boxes": int(rec.get("missed_gt_boxes", 0)),
                "num_gt_boxes": int(rec.get("num_gt_boxes", 0)),
                "num_pred_boxes": int(rec.get("num_pred_boxes", 0)),
            }
            metadata_list.append(meta_entry)

            if "image_rgb" in rec:
                img_rgb = rec["image_rgb"]
                gt_vis = _overlay_mask_and_boxes(img_rgb, rec.get("gt_mask"), rec.get("gt_boxes"))
                pred_vis = _overlay_mask_and_boxes(
                    img_rgb, rec.get("pred_mask"), rec.get("pred_boxes"), rec.get("pred_scores")
                )
                fig, axes = plt.subplots(1, 3, figsize=(9, 3.0), dpi=130)
                axes[0].imshow(img_rgb)
                axes[0].set_title("Input")
                axes[1].imshow(gt_vis)
                axes[1].set_title("GT")
                axes[2].imshow(pred_vis)
                dice_label = f"{dice_val:.2f}" if dice_val is not None else "N/A"
                axes[2].set_title(
                    f"Pred (Dice={dice_label}, Miss={meta_entry['missed_gt_boxes']})"
                )
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(meta_entry["sample_id"])).strip("_") or f"idx_{rank_idx}"
                img_p = out_dir / f"failure_{rank_idx + 1:02d}_{safe_sid}.png"
                fig.savefig(img_p, bbox_inches="tight")
                plt.close(fig)
                saved_images.append(str(img_p))

        json_path = out_dir / "failure_cases.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(metadata_list, f, indent=2, ensure_ascii=False)

        return {
            "json_path": str(json_path),
            "saved_images": saved_images,
            "count": len(metadata_list),
        }
