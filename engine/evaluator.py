# -*- coding: utf-8 -*-
"""Unified multi-task Evaluator with silent pycocotools mAP, composite scoring, and Industrial-C."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data.corruptions import CORRUPTION_TYPES, SEVERITY_LEVELS, build_corruption_fn
from data.datasets import IMAGENET_MEAN, IMAGENET_STD, multitask_collate_fn, normalize_image_to_tensor
from metrics.cls_metrics import ClassificationMeter
from metrics.det_metrics import DetectionMeter, count_missed_gt_boxes
from metrics.mtl_summary import compute_composite_score, extract_primary_task_scores
from metrics.seg_metrics import SegmentationMeter, compute_sample_fg_dice
from utils.seed import seed_worker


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

            if cls_meter is not None and "cls" in outputs:
                cls_meter.update(outputs["cls"], batch["cls_targets"])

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
                        "sample_fg_dice": 1.0,
                        "missed_gt_boxes": 0,
                        "num_gt_boxes": int(batch["det_boxes"][i].shape[0]),
                        "num_pred_boxes": 0,
                    }
                    if seg_preds_np is not None and gt_masks_np is not None:
                        gt_m = (gt_masks_np[i] > 0).astype(np.int64) if self.num_seg_classes == 1 else gt_masks_np[i]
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
