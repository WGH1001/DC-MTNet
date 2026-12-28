# -*- coding: utf-8 -*-
"""Unified multi-task Evaluator with silent pycocotools mAP, composite scoring, and Industrial-C."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data.corruptions import CORRUPTION_TYPES, SEVERITY_LEVELS, build_corruption_fn
from data.datasets import IMAGENET_MEAN, IMAGENET_STD, multitask_collate_fn, normalize_image_to_tensor
from data.mask_to_box import MorphBoxConfig, derive_cls_label_from_mask, extract_boxes_from_mask
from metrics.cls_metrics import ClassificationMeter
from metrics.det_metrics import DetectionMeter, count_missed_gt_boxes
from metrics.mtl_summary import compute_composite_score, extract_primary_task_scores
from metrics.seg_metrics import SegmentationMeter, compute_sample_fg_dice
from utils.seed import seed_worker


def _probs_to_binary_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert probabilities in [0, 1] to numerically safe logits for ClassificationMeter."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)


def _compute_batch_cls_correct(
    logits: torch.Tensor,
    targets: torch.Tensor,
    cls_mode: str,
) -> List[bool]:
    """Compute per-sample exact classification correctness booleans for McNemar testing."""
    mode = cls_mode.strip().lower()
    l_np = logits.detach().float().cpu().numpy()
    t_np = targets.detach().cpu().numpy()
    if mode == "binary":
        probs = 1.0 / (1.0 + np.exp(-np.clip(l_np.reshape(-1), -60.0, 60.0)))
        preds = (probs >= 0.5).astype(np.int64)
        y = (t_np.reshape(-1) > 0.5).astype(np.int64)
        return [bool(p == gt) for p, gt in zip(preds, y)]
    if mode == "multilabel":
        probs = 1.0 / (1.0 + np.exp(-np.clip(l_np, -60.0, 60.0)))
        preds = (probs >= 0.5).astype(np.int64)
        y = (t_np > 0.5).astype(np.int64)
        exact = (preds == y).all(axis=1)
        return [bool(x) for x in exact]
    # multiclass / multiclass_with_normal
    preds = l_np.argmax(axis=1).astype(np.int64)
    y = t_np.reshape(-1).astype(np.int64)
    return [bool(p == gt) for p, gt in zip(preds, y)]


def _denormalize_tensor_to_rgb_u8(tensor_chw: torch.Tensor) -> np.ndarray:
    """Convert ImageNet-normalized CHW float tensor back to uint8 RGB HWC image."""
    arr = tensor_chw.detach().float().cpu().numpy().transpose(1, 2, 0)
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)


class _TensorCorruptionDataset(Dataset):
    """Lightweight wrapper applying Industrial-C corruptions to datasets without a corruption_fn hook."""

    def __init__(self, base_ds: Dataset, corruption_fn: Any) -> None:
        self.base_ds = base_ds
        self.corruption_fn = corruption_fn

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = dict(self.base_ds[idx])
        img_u8 = _denormalize_tensor_to_rgb_u8(item["image"])
        corrupted = self.corruption_fn(img_u8, idx)
        item["image"] = normalize_image_to_tensor(corrupted)
        return item


class Evaluator:
    """Evaluates active tasks (cls / seg / det), composite best.pth score, and Industrial-C robustness."""

    def __init__(
        self,
        tasks: Sequence[str],
        cls_mode: str = "multilabel",
        num_cls_classes: int = 3,
        num_seg_classes: int = 4,
        num_det_classes: int = 3,
        det_conf_thresh: float = 0.05,
        det_nms_iou: float = 0.50,
        det_max_det: int = 100,
    ) -> None:
        self.tasks: List[str] = [t.strip().lower() for t in tasks]
        self.cls_mode = cls_mode
        self.num_cls_classes = int(num_cls_classes)
        self.num_seg_classes = int(num_seg_classes)
        self.num_det_classes = int(num_det_classes)
        self.det_conf_thresh = float(det_conf_thresh)
        self.det_nms_iou = float(det_nms_iou)
        self.det_max_det = int(det_max_det)

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        collect_per_sample: bool = False,
        keep_vis_arrays: bool = False,
    ) -> Dict[str, Any]:
        was_training = model.training
        model.eval().to(device)

        cls_meter = ClassificationMeter(self.cls_mode, self.num_cls_classes) if "cls" in self.tasks else None
        seg_meter = SegmentationMeter(self.num_seg_classes) if "seg" in self.tasks else None
        det_meter = DetectionMeter(self.num_det_classes, max_det=self.det_max_det) if "det" in self.tasks else None

        per_sample_records: List[Dict[str, Any]] = []
        amp_enabled = bool(use_amp) and device.type == "cuda"

        for batch in dataloader:
            images = batch["images"].to(device, non_blocking=True)
            b_size = int(images.shape[0])
            img_hw = (int(images.shape[2]), int(images.shape[3]))

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(images, return_diagnostics=False)

            seg_preds_np: Optional[np.ndarray] = None
            decoded_preds: Optional[List[Dict[str, torch.Tensor]]] = None
            cls_correct_batch: Optional[List[bool]] = None

            if cls_meter is not None and "cls" in outputs:
                cls_meter.update(outputs["cls"], batch["cls_targets"])
                if collect_per_sample:
                    cls_correct_batch = _compute_batch_cls_correct(
                        outputs["cls"], batch["cls_targets"], self.cls_mode
                    )

            if seg_meter is not None and "seg" in outputs and batch.get("seg_masks") is not None:
                seg_preds_np = seg_meter.update(outputs["seg"], batch["seg_masks"])

            if det_meter is not None and "det" in outputs:
                fcos_head = model.heads["det"]
                decoded_preds = fcos_head.decode_predictions(
                    det_outputs=outputs["det"],
                    img_hw=img_hw,
                    conf_thresh=self.det_conf_thresh,
                    nms_iou_thresh=self.det_nms_iou,
                    max_det=self.det_max_det,
                )
                det_meter.update(
                    decoded_preds=decoded_preds,
                    gt_boxes_list=batch["det_boxes"],
                    gt_labels_list=batch["det_labels"],
                    img_hw_list=[img_hw] * b_size,
                )

            if collect_per_sample:
                metas = batch.get("meta", [{} for _ in range(b_size)])
                gt_masks_np = (
                    batch["seg_masks"].detach().cpu().numpy() if batch.get("seg_masks") is not None else None
                )
                for i in range(b_size):
                    rec: Dict[str, Any] = {
                        "sample_id": metas[i].get("sample_id", f"sample_{len(per_sample_records)}"),
                        "image_rel_path": metas[i].get("image_rel_path", ""),
                        "cls_correct": cls_correct_batch[i] if cls_correct_batch is not None else None,
                        "has_fg_gt": False,
                        "sample_fg_dice": None,
                        "missed_gt_boxes": 0,
                        "num_gt_boxes": int(batch["det_boxes"][i].shape[0]),
                        "num_pred_boxes": 0,
                    }
                    if seg_preds_np is not None and gt_masks_np is not None:
                        gt_m = (gt_masks_np[i] > 0).astype(np.int64) if self.num_seg_classes == 1 else gt_masks_np[i]
                        rec["has_fg_gt"] = bool((gt_m > 0).any())
                        rec["sample_fg_dice"] = compute_sample_fg_dice(
                            seg_preds_np[i], gt_m, self.num_seg_classes
                        )
                    if decoded_preds is not None:
                        p_b = decoded_preds[i]["boxes"].detach().cpu().numpy().reshape(-1, 4)
                        p_l = decoded_preds[i]["labels"].detach().cpu().numpy().reshape(-1)
                        g_b = batch["det_boxes"][i].detach().cpu().numpy().reshape(-1, 4)
                        g_l = batch["det_labels"][i].detach().cpu().numpy().reshape(-1)
                        rec["num_pred_boxes"] = int(p_b.shape[0])
                        rec["missed_gt_boxes"] = count_missed_gt_boxes(p_b, p_l, g_b, g_l, iou_thresh=0.50)

                    if keep_vis_arrays:
                        rec["image_rgb"] = _denormalize_tensor_to_rgb_u8(batch["images"][i])
                        if gt_masks_np is not None:
                            rec["gt_mask"] = gt_masks_np[i].astype(np.uint8, copy=False)
                        if seg_preds_np is not None:
                            rec["pred_mask"] = seg_preds_np[i].astype(np.uint8, copy=False)
                        rec["gt_boxes"] = batch["det_boxes"][i].detach().cpu().numpy().reshape(-1, 4)
                        if decoded_preds is not None:
                            rec["pred_boxes"] = decoded_preds[i]["boxes"].detach().cpu().numpy().reshape(-1, 4)
                            rec["pred_scores"] = decoded_preds[i]["scores"].detach().cpu().numpy().reshape(-1)
                    per_sample_records.append(rec)

        metrics: Dict[str, Any] = {}
        if cls_meter is not None:
            metrics["cls"] = cls_meter.compute()
        if seg_meter is not None:
            metrics["seg"] = seg_meter.compute()
        if det_meter is not None:
            metrics["det"] = det_meter.compute()
            metrics["det_eval_backend"] = metrics["det"].get("backend")
        else:
            metrics["det_eval_backend"] = None

        metrics["primary_scores"] = extract_primary_task_scores(metrics, self.tasks)
        metrics["composite_score"] = compute_composite_score(metrics, self.tasks)
        if collect_per_sample:
            metrics["per_sample"] = per_sample_records

        if was_training:
            model.train()
        return metrics

    @torch.no_grad()
    def evaluate_industrial_c(
        self,
        model: nn.Module,
        dataset: Dataset,
        device: torch.device,
        batch_size: int = 8,
        num_workers: int = 0,
        corruptions: Sequence[str] = CORRUPTION_TYPES,
        severities: Sequence[int] = SEVERITY_LEVELS,
        base_seed: int = 42,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        clean_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Pure-inference evaluation across Industrial-C (5 corruptions x 5 severities) and mRR."""
        if clean_metrics is not None:
            clean_res = clean_metrics
        else:
            clean_loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                collate_fn=multitask_collate_fn,
                worker_init_fn=seed_worker if num_workers > 0 else None,
            )
            clean_res = self.evaluate(model, clean_loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype)

        has_hook = hasattr(dataset, "corruption_fn")
        orig_hook = getattr(dataset, "corruption_fn", None) if has_hook else None

        corrupted_results: Dict[str, Dict[str, Any]] = {}
        retention_by_task: Dict[str, List[float]] = {t: [] for t in self.tasks}
        retention_composite: List[float] = []

        try:
            for c_name in corruptions:
                corrupted_results[c_name] = {}
                for sev in severities:
                    fn = build_corruption_fn(c_name, int(sev), base_seed=base_seed)
                    if has_hook:
                        setattr(dataset, "corruption_fn", fn)
                        eval_ds: Dataset = dataset
                    else:
                        eval_ds = _TensorCorruptionDataset(dataset, fn)

                    loader = DataLoader(
                        eval_ds,
                        batch_size=batch_size,
                        shuffle=False,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        collate_fn=multitask_collate_fn,
                        worker_init_fn=seed_worker if num_workers > 0 else None,
                    )
                    res = self.evaluate(model, loader, device=device, use_amp=use_amp, amp_dtype=amp_dtype)
                    corrupted_results[c_name][str(int(sev))] = res

                    c_clean = max(float(clean_res["composite_score"]), 1e-8)
                    retention_composite.append(float(res["composite_score"]) / c_clean)
                    for t in self.tasks:
                        t_clean = max(float(clean_res["primary_scores"][t]), 1e-8)
                        retention_by_task[t].append(float(res["primary_scores"][t]) / t_clean)
        finally:
            if has_hook:
                setattr(dataset, "corruption_fn", orig_hook)

        return {
            "clean": clean_res,
            "corruptions": corrupted_results,
            "mRR_composite": float(np.mean(retention_composite)) if retention_composite else 0.0,
            "mRR_by_task": {
                t: (float(np.mean(vals)) if vals else 0.0) for t, vals in retention_by_task.items()
            },
        }

    @torch.no_grad()
    def evaluate_seg_postproc(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        morph_cfg: MorphBoxConfig = MorphBoxConfig(),
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        collect_per_sample: bool = True,
    ) -> Dict[str, Any]:
        """Zero-training hard baseline: derive Cls & Det strictly from STL-Seg predictions + morph postproc.

        - Cls: continuous per-class spatial max foreground probability -> ClassificationMeter (ROC-AUC/AP);
          hard pred_mask foreground presence -> Acc & Macro-F1 (and per-sample cls_correct).
        - Det: extract_boxes_from_mask(pred_mask, morph_cfg) scored by mean foreground pixel probability
          inside each derived box -> DetectionMeter (official pycocotools).
        - Timing: measures synchronized GPU forward + CPU morphological post-processing latency & FPS.
        """
        if "seg" not in getattr(model, "heads", {}):
            raise ValueError("evaluate_seg_postproc requires a model with an active 'seg' head.")

        was_training = model.training
        model.eval().to(device)
        use_cuda = device.type == "cuda"
        amp_enabled = bool(use_amp) and use_cuda

        cls_meter = ClassificationMeter(self.cls_mode, self.num_cls_classes)
        seg_meter = SegmentationMeter(self.num_seg_classes)
        det_meter = DetectionMeter(self.num_det_classes, max_det=self.det_max_det) if self.num_det_classes > 0 else None

        hard_cls_preds_list: List[np.ndarray] = []
        cls_targets_list: List[np.ndarray] = []
        per_sample_records: List[Dict[str, Any]] = []

        total_fwd_sec = 0.0
        total_post_sec = 0.0
        total_images = 0

        for batch in dataloader:
            images = batch["images"].to(device, non_blocking=True)
            b_size = int(images.shape[0])
            h_img, w_img = int(images.shape[2]), int(images.shape[3])
            img_hw = (h_img, w_img)
            total_images += b_size

            if use_cuda:
                torch.cuda.synchronize(device)
            t_fwd0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                outputs = model(images, return_diagnostics=False)
            if use_cuda:
                torch.cuda.synchronize(device)
            total_fwd_sec += time.perf_counter() - t_fwd0

            seg_logits = outputs["seg"].float()
            seg_preds_np = seg_meter.update(seg_logits, batch["seg_masks"])

            t_post0 = time.perf_counter()
            min_area_px = max(1, int(morph_cfg.min_area_px))
            if self.num_seg_classes == 1:
                fg_probs_np = torch.sigmoid(seg_logits).cpu().numpy()  # (B, 1, H, W)
                max_fg = fg_probs_np[:, 0].max(axis=(1, 2))            # (B,)
                cls_logits_cont = torch.from_numpy(_probs_to_binary_logits(max_fg[:, None]))
                hard_preds = np.asarray(
                    [1 if int((seg_preds_np[i] > 0).sum()) >= min_area_px else 0 for i in range(b_size)],
                    dtype=np.int64,
                )
            else:
                probs_np = torch.softmax(seg_logits, dim=1).cpu().numpy()  # (B, C_seg, H, W)
                fg_probs_np = probs_np[:, 1:]                              # (B, K_fg, H, W)
                max_fg = fg_probs_np.max(axis=(2, 3))                      # (B, K_fg)
                if self.cls_mode == "multilabel":
                    cls_logits_cont = torch.from_numpy(_probs_to_binary_logits(max_fg))
                    hard_preds = np.stack(
                        [
                            np.asarray(
                                [1 if int((seg_preds_np[i] == c).sum()) >= min_area_px else 0 for i in range(b_size)],
                                dtype=np.int64,
                            )
                            for c in range(1, self.num_seg_classes)
                        ],
                        axis=1,
                    )
                else:
                    # multiclass_with_normal: class 0 score = 1 - max foreground prob; 1..K_fg = per-class max
                    p_bg = np.clip(1.0 - max_fg.max(axis=1, keepdims=True), 1e-6, 1.0)
                    raw_scores = np.concatenate([p_bg, np.clip(max_fg, 1e-6, 1.0)], axis=1)
                    probs_cls = raw_scores / np.maximum(raw_scores.sum(axis=1, keepdims=True), 1e-12)
                    cls_logits_cont = torch.from_numpy(np.log(np.clip(probs_cls, 1e-6, 1.0)).astype(np.float32))
                    hard_preds = np.asarray(
                        [
                            derive_cls_label_from_mask(
                                seg_preds_np[i],
                                cls_mode=self.cls_mode,
                                num_fg_classes=self.num_det_classes,
                                min_area_px=min_area_px,
                            )
                            for i in range(b_size)
                        ],
                        dtype=np.int64,
                    )

            cls_meter.update(cls_logits_cont, batch["cls_targets"])
            hard_cls_preds_list.append(hard_preds)
            cls_targets_np = batch["cls_targets"].detach().cpu().numpy()
            cls_targets_list.append(cls_targets_np)

            decoded_preds: List[Dict[str, torch.Tensor]] = []
            if det_meter is not None:
                for i in range(b_size):
                    boxes_np, labels_np, _ = extract_boxes_from_mask(
                        seg_preds_np[i],
                        num_fg_classes=self.num_det_classes,
                        cfg=morph_cfg,
                    )
                    if boxes_np.shape[0] > 0:
                        scores_list: List[float] = []
                        for box, lbl in zip(boxes_np, labels_np):
                            ix1 = max(0, min(w_img - 1, int(math.floor(float(box[0])))))
                            iy1 = max(0, min(h_img - 1, int(math.floor(float(box[1])))))
                            ix2 = max(ix1 + 1, min(w_img, int(math.ceil(float(box[2])))))
                            iy2 = max(iy1 + 1, min(h_img, int(math.ceil(float(box[3])))))
                            cls_ch = min(int(lbl), fg_probs_np.shape[1] - 1)
                            roi_p = fg_probs_np[i, cls_ch, iy1:iy2, ix1:ix2]
                            fg_roi = seg_preds_np[i, iy1:iy2, ix1:ix2] == (int(lbl) + 1)
                            if bool(fg_roi.any()):
                                scores_list.append(float(roi_p[fg_roi].mean()))
                            else:
                                scores_list.append(float(roi_p.mean()) if roi_p.size > 0 else 0.5)
                        scores_np = np.asarray(scores_list, dtype=np.float32)
                    else:
                        scores_np = np.zeros((0,), dtype=np.float32)

                    decoded_preds.append(
                        {
                            "boxes": torch.from_numpy(boxes_np.astype(np.float32)),
                            "scores": torch.from_numpy(scores_np),
                            "labels": torch.from_numpy(labels_np.astype(np.int64)),
                        }
                    )
            total_post_sec += time.perf_counter() - t_post0

            if det_meter is not None:
                det_meter.update(
                    decoded_preds=decoded_preds,
                    gt_boxes_list=batch["det_boxes"],
                    gt_labels_list=batch["det_labels"],
                    img_hw_list=[img_hw] * b_size,
                )

            if collect_per_sample:
                metas = batch.get("meta", [{} for _ in range(b_size)])
                gt_masks_np = (
                    batch["seg_masks"].detach().cpu().numpy() if batch.get("seg_masks") is not None else None
                )
                for i in range(b_size):
                    if self.cls_mode == "binary":
                        c_ok = bool(int(hard_preds[i]) == int(float(cls_targets_np[i].reshape(-1)[0]) > 0.5))
                    elif self.cls_mode == "multilabel":
                        y_row = (cls_targets_np[i] > 0.5).astype(np.int64)
                        c_ok = bool((hard_preds[i] == y_row).all())
                    else:
                        c_ok = bool(int(hard_preds[i]) == int(cls_targets_np[i]))

                    rec: Dict[str, Any] = {
                        "sample_id": metas[i].get("sample_id", f"sample_{len(per_sample_records)}"),
                        "image_rel_path": metas[i].get("image_rel_path", ""),
                        "cls_correct": c_ok,
                        "has_fg_gt": False,
                        "sample_fg_dice": None,
                        "missed_gt_boxes": 0,
                        "num_gt_boxes": int(batch["det_boxes"][i].shape[0]),
                        "num_pred_boxes": 0,
                    }
                    if gt_masks_np is not None:
                        gt_m = (gt_masks_np[i] > 0).astype(np.int64) if self.num_seg_classes == 1 else gt_masks_np[i]
                        rec["has_fg_gt"] = bool((gt_m > 0).any())
                        rec["sample_fg_dice"] = compute_sample_fg_dice(
                            seg_preds_np[i], gt_m, self.num_seg_classes
                        )
                    if det_meter is not None:
                        p_b = decoded_preds[i]["boxes"].numpy().reshape(-1, 4)
                        p_l = decoded_preds[i]["labels"].numpy().reshape(-1)
                        g_b = batch["det_boxes"][i].detach().cpu().numpy().reshape(-1, 4)
                        g_l = batch["det_labels"][i].detach().cpu().numpy().reshape(-1)
                        rec["num_pred_boxes"] = int(p_b.shape[0])
                        rec["missed_gt_boxes"] = count_missed_gt_boxes(p_b, p_l, g_b, g_l, iou_thresh=0.50)
                    per_sample_records.append(rec)

        # Combine continuous ROC-AUC/AP with hard pred_mask foreground-presence Acc/Macro-F1
        cls_res = cls_meter.compute()
        if hard_cls_preds_list:
            h_preds = np.concatenate(hard_cls_preds_list, axis=0)
            y_all = np.concatenate(cls_targets_list, axis=0)
            if self.cls_mode == "binary":
                y_bin = (y_all.reshape(-1) > 0.5).astype(np.int64)
                p_bin = h_preds.reshape(-1).astype(np.int64)
                cls_res["acc"] = float(accuracy_score(y_bin, p_bin))
                cls_res["macro_f1"] = float(f1_score(y_bin, p_bin, average="macro", zero_division=0))
            elif self.cls_mode == "multilabel":
                y_ml = (y_all > 0.5).astype(np.int64)
                p_ml = h_preds.astype(np.int64)
                cls_res["acc"] = float((p_ml == y_ml).all(axis=1).mean())
                cls_res["elem_acc"] = float((p_ml == y_ml).mean())
                cls_res["macro_f1"] = float(f1_score(y_ml, p_ml, average="macro", zero_division=0))
            else:
                y_mc = y_all.reshape(-1).astype(np.int64)
                p_mc = h_preds.reshape(-1).astype(np.int64)
                cls_res["acc"] = float(accuracy_score(y_mc, p_mc))
                cls_res["macro_f1"] = float(f1_score(y_mc, p_mc, average="macro", zero_division=0))

        seg_res = seg_meter.compute()
        eval_tasks = ["cls", "seg"]
        metrics: Dict[str, Any] = {"cls": cls_res, "seg": seg_res}
        if det_meter is not None:
            metrics["det"] = det_meter.compute()
            metrics["det_eval_backend"] = metrics["det"].get("backend")
            eval_tasks.append("det")
        else:
            metrics["det_eval_backend"] = None

        metrics["primary_scores"] = extract_primary_task_scores(metrics, eval_tasks)
        metrics["composite_score"] = compute_composite_score(metrics, eval_tasks)

        denom_n = float(max(total_images, 1))
        avg_fwd_ms = (total_fwd_sec / denom_n) * 1000.0
        avg_post_ms = (total_post_sec / denom_n) * 1000.0
        avg_total_ms = avg_fwd_ms + avg_post_ms
        metrics["timing"] = {
            "num_images": int(total_images),
            "avg_forward_ms": avg_fwd_ms,
            "avg_postproc_ms": avg_post_ms,
            "avg_total_ms": avg_total_ms,
            "end_to_end_fps": 1000.0 / max(avg_total_ms, 1e-9),
            "morph_box": morph_cfg.to_dict(),
        }
        if collect_per_sample:
            metrics["per_sample"] = per_sample_records

        if was_training:
            model.train()
        return metrics


def build_evaluator(cfg: Dict[str, Any], tasks: Sequence[str]) -> Evaluator:
    """Instantiate Evaluator from resolved YAML config."""
    data_cfg = cfg.get("data", {})
    eval_cfg = cfg.get("eval", {})
    return Evaluator(
        tasks=tasks,
        cls_mode=data_cfg.get("cls_mode", "multilabel"),
        num_cls_classes=int(data_cfg.get("num_cls_classes", 3)),
        num_seg_classes=int(data_cfg.get("num_seg_classes", 4)),
        num_det_classes=int(data_cfg.get("num_det_classes", 3)),
        det_conf_thresh=float(eval_cfg.get("det_conf_thresh", 0.05)),
        det_nms_iou=float(eval_cfg.get("det_nms_iou", 0.50)),
        det_max_det=int(eval_cfg.get("det_max_det", 100)),
    )
