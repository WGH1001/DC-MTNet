# -*- coding: utf-8 -*-
"""COCO-protocol object detection metrics (mAP@50, mAP@50:95, AR@100).

Uses silent pycocotools (stdout redirected) whenever installed (e.g. Featurize Linux),
and transparently falls back to an exact COCO 101-point interpolated NumPy evaluator
when pycocotools is unavailable (e.g. lightweight local Windows unit-test environment).
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix (N, M) for xyxy boxes."""
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def count_missed_gt_boxes(
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_thresh: float = 0.50,
) -> int:
    """Count unmatched ground-truth boxes at IoU >= iou_thresh for Failure Cases ranking."""
    if gt_boxes.shape[0] == 0:
        return 0
    if pred_boxes.shape[0] == 0:
        return int(gt_boxes.shape[0])

    missed = 0
    for c in np.unique(gt_labels):
        g_idx = np.where(gt_labels == c)[0]
        p_idx = np.where(pred_labels == c)[0]
        if p_idx.size == 0:
            missed += int(g_idx.size)
            continue
        iou = _box_iou_matrix(gt_boxes[g_idx], pred_boxes[p_idx])
        matched_p = set()
        for gi in range(g_idx.size):
            best_pi = -1
            best_iou = iou_thresh
            for pi in range(p_idx.size):
                if pi in matched_p:
                    continue
                if iou[gi, pi] >= best_iou:
                    best_iou = float(iou[gi, pi])
                    best_pi = pi
            if best_pi >= 0:
                matched_p.add(best_pi)
            else:
                missed += 1
    return missed


class DetectionMeter:
    """Accumulates per-image detections & GTs and computes COCO mAP@50, mAP@50:95, AR@100."""

    def __init__(self, num_classes: int, max_det: int = 100) -> None:
        self.num_classes = int(num_classes)
        self.max_det = int(max_det)
        self._records: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._records.clear()

    def update(
        self,
        decoded_preds: Sequence[Dict[str, torch.Tensor]],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        img_hw_list: Sequence[Tuple[int, int]],
    ) -> None:
        for pred, g_boxes, g_labels, hw in zip(decoded_preds, gt_boxes_list, gt_labels_list, img_hw_list):
            p_boxes = pred["boxes"].detach().float().cpu().numpy().reshape(-1, 4)
            p_scores = pred["scores"].detach().float().cpu().numpy().reshape(-1)
            p_labels = pred["labels"].detach().to(torch.int64).cpu().numpy().reshape(-1)

            if p_scores.shape[0] > self.max_det:
                order = np.argsort(-p_scores)[: self.max_det]
                p_boxes = p_boxes[order]
                p_scores = p_scores[order]
                p_labels = p_labels[order]

            self._records.append(
                {
                    "image_id": len(self._records) + 1,
                    "height": int(hw[0]),
                    "width": int(hw[1]),
                    "pred_boxes": p_boxes,
                    "pred_scores": p_scores,
                    "pred_labels": p_labels,
                    "gt_boxes": g_boxes.detach().float().cpu().numpy().reshape(-1, 4),
                    "gt_labels": g_labels.detach().to(torch.int64).cpu().numpy().reshape(-1),
                }
            )

    def _eval_pycocotools(self) -> Dict[str, Any]:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        images = []
        annotations = []
        detections = []
        ann_id = 1

        for rec in self._records:
            img_id = rec["image_id"]
            images.append({"id": img_id, "height": rec["height"], "width": rec["width"]})
            for box, lbl in zip(rec["gt_boxes"], rec["gt_labels"]):
                x1, y1, x2, y2 = [float(v) for v in box]
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if w <= 0.0 or h <= 0.0:
                    continue
                annotations.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(lbl) + 1,
                        "bbox": [x1, y1, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            for box, sc, lbl in zip(rec["pred_boxes"], rec["pred_scores"], rec["pred_labels"]):
                x1, y1, x2, y2 = [float(v) for v in box]
                w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if w <= 0.0 or h <= 0.0:
                    continue
                detections.append(
                    {
                        "image_id": img_id,
                        "category_id": int(lbl) + 1,
                        "bbox": [x1, y1, w, h],
                        "score": float(sc),
                    }
                )

        if not annotations or not detections:
            return {"mAP50": 0.0, "mAP50_95": 0.0, "AR100": 0.0, "backend": "pycocotools"}

        categories = [{"id": c + 1, "name": f"cls_{c}"} for c in range(self.num_classes)]
        gt_dict = {
            "info": {},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }

        # Strictly silent pycocotools invocation (suppresses verbose stdout tables)
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO()
            coco_gt.dataset = gt_dict
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(detections)
            coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
            coco_eval.params.maxDets = [1, 10, self.max_det]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

        stats = coco_eval.stats
        return {
            "mAP50_95": float(max(0.0, stats[0])),
            "mAP50": float(max(0.0, stats[1])),
            "AR100": float(max(0.0, stats[8])),
            "backend": "pycocotools",
        }

    def _eval_coco101_numpy(self) -> Dict[str, Any]:
        """Exact COCO 101-point interpolated AP over IoU=0.50:0.05:0.95 & maxDet=100."""
        iou_thresholds = np.linspace(0.50, 0.95, 10)
        recall_grid = np.linspace(0.0, 1.0, 101)

        total_gts = sum(rec["gt_boxes"].shape[0] for rec in self._records)
        total_preds = sum(rec["pred_boxes"].shape[0] for rec in self._records)
        if total_gts == 0 or total_preds == 0:
            return {"mAP50": 0.0, "mAP50_95": 0.0, "AR100": 0.0, "backend": "numpy_fallback"}

        aps_per_cls_thr = np.full((self.num_classes, len(iou_thresholds)), np.nan, dtype=np.float64)
        ars_per_cls_thr = np.full((self.num_classes, len(iou_thresholds)), np.nan, dtype=np.float64)

        for cls_id in range(self.num_classes):
            gt_by_img: Dict[int, np.ndarray] = {}
            n_gt_cls = 0
            all_preds: List[Tuple[float, int, np.ndarray]] = []

            for rec in self._records:
                img_id = rec["image_id"]
                g_mask = rec["gt_labels"] == cls_id
                if bool(g_mask.any()):
                    g_b = rec["gt_boxes"][g_mask]
                    gt_by_img[img_id] = g_b
                    n_gt_cls += int(g_b.shape[0])

                p_mask = rec["pred_labels"] == cls_id
                if bool(p_mask.any()):
                    p_b = rec["pred_boxes"][p_mask]
                    p_s = rec["pred_scores"][p_mask]
                    for box, sc in zip(p_b, p_s):
                        all_preds.append((float(sc), img_id, box))

            if n_gt_cls == 0:
                continue
            if not all_preds:
                aps_per_cls_thr[cls_id, :] = 0.0
                ars_per_cls_thr[cls_id, :] = 0.0
                continue

            all_preds.sort(key=lambda x: -x[0])

            for t_idx, thr in enumerate(iou_thresholds):
                matched = {img_id: np.zeros(boxes.shape[0], dtype=bool) for img_id, boxes in gt_by_img.items()}
                tp = np.zeros(len(all_preds), dtype=np.float64)
                fp = np.zeros(len(all_preds), dtype=np.float64)

                for p_i, (_, img_id, box) in enumerate(all_preds):
                    if img_id not in gt_by_img:
                        fp[p_i] = 1.0
                        continue
                    g_boxes = gt_by_img[img_id]
                    ious = _box_iou_matrix(box[None, :], g_boxes)[0]
                    best_j = int(np.argmax(ious))
                    if ious[best_j] >= thr and not matched[img_id][best_j]:
                        matched[img_id][best_j] = True
                        tp[p_i] = 1.0
                    else:
                        fp[p_i] = 1.0

                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                recalls = tp_cum / float(n_gt_cls)
                precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

                # Monotonic precision envelope
                for k in range(len(precisions) - 2, -1, -1):
                    if precisions[k] < precisions[k + 1]:
                        precisions[k] = precisions[k + 1]

                interp_p = np.zeros(101, dtype=np.float64)
                for r_i, r_thr in enumerate(recall_grid):
                    inds = np.where(recalls >= r_thr)[0]
                    if inds.size > 0:
                        interp_p[r_i] = precisions[inds[0]]

                aps_per_cls_thr[cls_id, t_idx] = float(interp_p.mean())
                ars_per_cls_thr[cls_id, t_idx] = float(recalls[-1])

        valid_50 = aps_per_cls_thr[:, 0]
        map50 = float(np.nanmean(valid_50)) if not np.all(np.isnan(valid_50)) else 0.0
        map50_95 = float(np.nanmean(aps_per_cls_thr)) if not np.all(np.isnan(aps_per_cls_thr)) else 0.0
        ar100 = float(np.nanmean(ars_per_cls_thr)) if not np.all(np.isnan(ars_per_cls_thr)) else 0.0
        return {
            "mAP50": map50,
            "mAP50_95": map50_95,
            "AR100": ar100,
            "backend": "numpy_fallback",
        }

    def compute(self) -> Dict[str, Any]:
        try:
            import pycocotools  # noqa: F401
            return self._eval_pycocotools()
        except ImportError:
            return self._eval_coco101_numpy()
