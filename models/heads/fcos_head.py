# -*- coding: utf-8 -*-
"""Lightweight anchor-free FCOS-lite detection head with fairness-gated mask assignment switch."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms

from models.adapters.foda import make_group_norm

DEFAULT_LEVEL_RANGES: Tuple[Tuple[float, float], ...] = (
    (0.0, 32.0),
    (32.0, 64.0),
    (64.0, 128.0),
    (128.0, 1e8),
)


class _DWSeparableBlock(nn.Module):
    """Lightweight depthwise-separable conv block for shared FCOS-lite towers."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            make_group_norm(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FCOSLiteHead(nn.Module):
    """4-level (P2-P5, strides 4/8/16/32) anchor-free FCOS-lite detector head.

    Fairness boundary:
      - `use_mask_guided_assign` defaults to False (standard FCOS Center-Sampling only)
        so main SOTA comparisons (E1) are 100% fair against single-task detectors.
      - Can be turned on exclusively in E2 ablation when pixel masks are present.
      - Automatically disabled whenever gt_masks is None (e.g. PKU-Market-PCB).
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        num_classes: int,
        fpn_dim: int = 128,
        strides: Sequence[int] = (4, 8, 16, 32),
        center_sampling_radius: float = 1.5,
        level_ranges: Sequence[Tuple[float, float]] = DEFAULT_LEVEL_RANGES,
        use_mask_guided_assign: bool = False,
        mask_bg_ratio_thresh: float = 0.70,
        prior_prob: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.fpn_dim = int(fpn_dim)
        self.strides = [int(s) for s in strides]
        self.center_sampling_radius = float(center_sampling_radius)
        self.level_ranges = [(float(lo), float(hi)) for lo, hi in level_ranges]
        self.use_mask_guided_assign = bool(use_mask_guided_assign)
        self.mask_bg_ratio_thresh = float(mask_bg_ratio_thresh)

        # Lightweight 4-level FPN
        self.laterals = nn.ModuleList(
            [nn.Conv2d(int(c), self.fpn_dim, kernel_size=1, bias=False) for c in in_channels]
        )
        self.fpn_smooth = nn.ModuleList([_DWSeparableBlock(self.fpn_dim) for _ in in_channels])

        # Shared lightweight towers across all 4 pyramid levels
        self.cls_tower = nn.Sequential(_DWSeparableBlock(self.fpn_dim), _DWSeparableBlock(self.fpn_dim))
        self.reg_tower = nn.Sequential(_DWSeparableBlock(self.fpn_dim), _DWSeparableBlock(self.fpn_dim))

        self.cls_pred = nn.Conv2d(self.fpn_dim, self.num_classes, kernel_size=1, bias=True)
        self.ctr_pred = nn.Conv2d(self.fpn_dim, 1, kernel_size=1, bias=True)
        self.reg_pred = nn.Conv2d(self.fpn_dim, 4, kernel_size=1, bias=True)
        self.scales = nn.Parameter(torch.ones(len(self.strides), dtype=torch.float32))

        # Focal-loss stability prior bias initialization
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_pred.bias, bias_val)
        nn.init.constant_(self.ctr_pred.bias, 0.0)
        nn.init.constant_(self.reg_pred.bias, 0.0)

    def forward(self, feats: List[torch.Tensor]) -> Dict[str, Any]:
        """Accept 4-stage pyramid [F1..F4] -> dict of multi-level cls/reg/ctr predictions."""
        l1, l2, l3, l4 = [lat(f) for lat, f in zip(self.laterals, feats)]

        p5 = l4
        p4 = l3 + F.interpolate(p5, size=l3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = l2 + F.interpolate(p4, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = l1 + F.interpolate(p3, size=l1.shape[-2:], mode="bilinear", align_corners=False)

        pyramid = [smooth(p) for smooth, p in zip(self.fpn_smooth, (p2, p3, p4, p5))]

        cls_logits: List[torch.Tensor] = []
        reg_preds: List[torch.Tensor] = []
        ctr_logits: List[torch.Tensor] = []

        for lvl, (p_feat, stride) in enumerate(zip(pyramid, self.strides)):
            cls_h = self.cls_tower(p_feat)
            reg_h = self.reg_tower(p_feat)

            cls_logits.append(self.cls_pred(cls_h))
            ctr_logits.append(self.ctr_pred(cls_h))

            # Clamp exponent strictly to [-6, 6] to prevent FP16 AMP overflow while keeping (l,t,r,b) > 0
            raw_reg = self.reg_pred(reg_h)
            scale_l = self.scales[lvl].to(dtype=raw_reg.dtype)
            reg = torch.exp(torch.clamp(scale_l * raw_reg, min=-6.0, max=6.0)) * float(stride)
            reg_preds.append(reg)

        return {
            "cls_logits": cls_logits,
            "reg_preds": reg_preds,
            "ctr_logits": ctr_logits,
            "strides": list(self.strides),
        }

    def compute_locations(
        self,
        level_shapes: Sequence[Tuple[int, int]],
        device: torch.device,
    ) -> List[torch.Tensor]:
        """Generate (H_l * W_l, 2) grid centers (x, y) in input pixel coordinates for each level."""
        locations: List[torch.Tensor] = []
        for (h_l, w_l), stride in zip(level_shapes, self.strides):
            shifts_x = torch.arange(0, w_l, device=device, dtype=torch.float32) * stride + stride * 0.5
            shifts_y = torch.arange(0, h_l, device=device, dtype=torch.float32) * stride + stride * 0.5
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            locs = torch.stack([shift_x.reshape(-1), shift_y.reshape(-1)], dim=-1)
            locations.append(locs)
        return locations

    @torch.no_grad()
    def assign_targets(
        self,
        locations: Sequence[torch.Tensor],
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        gt_masks: Optional[torch.Tensor] = None,
        use_mask_guided: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Assign FCOS targets across all pyramid locations for a batch.

        Returns:
            cls_targets: LongTensor (B, N_total) where -1 is background and 0..K-1 is foreground class.
            reg_targets: FloatTensor (B, N_total, 4) target (l*, t*, r*, b*) in pixels.
            ctr_targets: FloatTensor (B, N_total) target center-ness in [0, 1].
            pos_mask: BoolTensor (B, N_total).
        """
        effective_mask_guided = (
            self.use_mask_guided_assign if use_mask_guided is None else bool(use_mask_guided)
        ) and (gt_masks is not None)

        device = locations[0].device
        all_locs = torch.cat(list(locations), dim=0)  # (N_total, 2)
        n_total = all_locs.shape[0]
        batch_size = len(gt_boxes_list)

        level_ids = torch.cat(
            [
                torch.full((loc.shape[0],), lvl_i, device=device, dtype=torch.long)
                for lvl_i, loc in enumerate(locations)
            ]
        )
        level_strides = torch.cat(
            [
                torch.full((loc.shape[0],), float(s), device=device)
                for loc, s in zip(locations, self.strides)
            ]
        )
        level_min_s = torch.cat(
            [
                torch.full((loc.shape[0],), lo, device=device)
                for loc, (lo, _) in zip(locations, self.level_ranges)
            ]
        )
        level_max_s = torch.cat(
            [
                torch.full((loc.shape[0],), hi, device=device)
                for loc, (_, hi) in zip(locations, self.level_ranges)
            ]
        )

        cls_targets = torch.full((batch_size, n_total), -1, dtype=torch.long, device=device)
        reg_targets = torch.zeros((batch_size, n_total, 4), dtype=torch.float32, device=device)
        ctr_targets = torch.zeros((batch_size, n_total), dtype=torch.float32, device=device)
        pos_mask = torch.zeros((batch_size, n_total), dtype=torch.bool, device=device)

        xs = all_locs[:, 0]  # (N,)
        ys = all_locs[:, 1]  # (N,)

        for b in range(batch_size):
            boxes = gt_boxes_list[b].to(device=device, dtype=torch.float32)
            labels = gt_labels_list[b].to(device=device, dtype=torch.long)
            m = boxes.shape[0]
            if m == 0:
                continue

            # (N, M) distances to 4 box edges
            l_dist = xs[:, None] - boxes[None, :, 0]
            t_dist = ys[:, None] - boxes[None, :, 1]
            r_dist = boxes[None, :, 2] - xs[:, None]
            b_dist = boxes[None, :, 3] - ys[:, None]
            ltrb = torch.stack([l_dist, t_dist, r_dist, b_dist], dim=-1)  # (N, M, 4)

            in_box = ltrb.min(dim=-1).values > 0.0
            max_reg = ltrb.max(dim=-1).values
            in_scale = (max_reg >= level_min_s[:, None]) & (max_reg <= level_max_s[:, None])

            # Center sampling box
            cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
            cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
            rad = self.center_sampling_radius * level_strides[:, None]
            c_x1 = torch.maximum(boxes[None, :, 0], cx[None, :] - rad)
            c_y1 = torch.maximum(boxes[None, :, 1], cy[None, :] - rad)
            c_x2 = torch.minimum(boxes[None, :, 2], cx[None, :] + rad)
            c_y2 = torch.minimum(boxes[None, :, 3], cy[None, :] + rad)
            in_center = (
                (xs[:, None] >= c_x1)
                & (xs[:, None] <= c_x2)
                & (ys[:, None] >= c_y1)
                & (ys[:, None] <= c_y2)
            )

            eligible = in_box & in_scale & in_center

            # Optional mask-guided filtering for slender defects (E2 ablation only; off in E1)
            if effective_mask_guided and gt_masks is not None:
                mask_b = gt_masks[b].to(device=device)
                hm, wm = mask_b.shape
                ix = xs.long().clamp(0, wm - 1)
                iy = ys.long().clamp(0, hm - 1)

                for g_idx in range(m):
                    bx1 = int(max(0, math.floor(float(boxes[g_idx, 0]))))
                    by1 = int(max(0, math.floor(float(boxes[g_idx, 1]))))
                    bx2 = int(min(wm, math.ceil(float(boxes[g_idx, 2]))))
                    by2 = int(min(hm, math.ceil(float(boxes[g_idx, 3]))))
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    fg_cls = int(labels[g_idx].item()) + 1
                    # Binary segmentation masks store foreground as 1
                    cls_mask = (mask_b == fg_cls) if int(mask_b.max().item()) >= fg_cls else (mask_b > 0)
                    roi = cls_mask[by1:by2, bx1:bx2]
                    bg_ratio = 1.0 - float(roi.float().mean().item())
                    if bg_ratio > self.mask_bg_ratio_thresh and bool(roi.any()):
                        # 1-grid-tolerant dilation via 5x5 max pool
                        dilated = (
                            F.max_pool2d(cls_mask.float()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
                            > 0.5
                        )
                        on_fg = dilated[iy, ix]
                        guided = in_box[:, g_idx] & in_scale[:, g_idx] & on_fg
                        if bool(guided.any()):
                            eligible[:, g_idx] = guided
                        else:
                            # Fallback to nearest point to mask foreground centroid
                            fg_ys, fg_xs = torch.where(roi)
                            mcx = bx1 + fg_xs.float().mean()
                            mcy = by1 + fg_ys.float().mean()
                            d2 = (xs - mcx).pow(2) + (ys - mcy).pow(2)
                            nearest = int(torch.argmin(d2).item())
                            eligible[:, g_idx] = False
                            eligible[nearest, g_idx] = True

            # Guarantee every GT box gets at least 1 positive location on its scale-matched FPN level
            # (tiny boxes with max_half <= level_ranges[0][1] strictly fall back onto P2 stride=4)
            for g_idx in range(m):
                if not bool(eligible[:, g_idx].any()):
                    bw = float(boxes[g_idx, 2] - boxes[g_idx, 0])
                    bh = float(boxes[g_idx, 3] - boxes[g_idx, 1])
                    max_half = 0.5 * max(bw, bh)
                    target_lvl = len(self.level_ranges) - 1
                    for lvl_i, (lo, hi) in enumerate(self.level_ranges):
                        if max_half <= hi:
                            target_lvl = lvl_i
                            break
                    lvl_indices = torch.where(level_ids == target_lvl)[0]
                    if lvl_indices.numel() == 0:
                        lvl_indices = torch.arange(n_total, device=device)
                    d2_lvl = (xs[lvl_indices] - cx[g_idx]).pow(2) + (ys[lvl_indices] - cy[g_idx]).pow(2)
                    nearest = int(lvl_indices[int(torch.argmin(d2_lvl).item())].item())
                    eligible[nearest, g_idx] = True

            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])  # (M,)
            area_mat = areas[None, :].expand(n_total, m).clone()
            area_mat[~eligible] = float("inf")

            min_area, matched_gt = area_mat.min(dim=1)
            valid_pos = torch.isfinite(min_area)

            if bool(valid_pos.any()):
                pos_idx = torch.where(valid_pos)[0]
                gt_idx = matched_gt[pos_idx]
                raw_ltrb = ltrb[pos_idx, gt_idx]
                outside_box = raw_ltrb.min(dim=-1).values <= 0.0
                matched_ltrb = raw_ltrb.clamp(min=1e-3)

                cls_targets[b, pos_idx] = labels[gt_idx]
                reg_targets[b, pos_idx] = matched_ltrb
                pos_mask[b, pos_idx] = True

                lr_min = torch.minimum(matched_ltrb[:, 0], matched_ltrb[:, 2])
                lr_max = torch.maximum(matched_ltrb[:, 0], matched_ltrb[:, 2])
                tb_min = torch.minimum(matched_ltrb[:, 1], matched_ltrb[:, 3])
                tb_max = torch.maximum(matched_ltrb[:, 1], matched_ltrb[:, 3])
                ctr_val = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max))
                # Floor out-of-box fallback ctr_target at 0.25 so tiny-box CIoU weight is never crushed to 0
                ctr_targets[b, pos_idx] = torch.where(outside_box, ctr_val.clamp(min=0.25), ctr_val)

        return {
            "cls_targets": cls_targets,
            "reg_targets": reg_targets,
            "ctr_targets": ctr_targets,
            "pos_mask": pos_mask,
        }

    @torch.no_grad()
    def decode_predictions(
        self,
        det_outputs: Dict[str, Any],
        img_hw: Tuple[int, int],
        conf_thresh: float = 0.05,
        nms_iou_thresh: float = 0.50,
        max_det: int = 100,
        pre_nms_topk: int = 1000,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decode multi-level FCOS-lite outputs into per-image NMS-filtered Pascal-VOC detections."""
        cls_logits_list: List[torch.Tensor] = det_outputs["cls_logits"]
        reg_preds_list: List[torch.Tensor] = det_outputs["reg_preds"]
        ctr_logits_list: List[torch.Tensor] = det_outputs["ctr_logits"]

        batch_size = cls_logits_list[0].shape[0]
        device = cls_logits_list[0].device
        h_img, w_img = int(img_hw[0]), int(img_hw[1])

        level_shapes = [(t.shape[2], t.shape[3]) for t in cls_logits_list]
        locations = self.compute_locations(level_shapes, device=device)

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            all_boxes: List[torch.Tensor] = []
            all_scores: List[torch.Tensor] = []
            all_labels: List[torch.Tensor] = []

            for cls_l, reg_l, ctr_l, locs in zip(cls_logits_list, reg_preds_list, ctr_logits_list, locations):
                cls_prob = torch.sigmoid(cls_l[b].float()).permute(1, 2, 0).reshape(-1, self.num_classes)
                ctr_prob = torch.sigmoid(ctr_l[b].float()).permute(1, 2, 0).reshape(-1, 1)
                scores = torch.sqrt((cls_prob * ctr_prob).clamp(min=0.0))  # (N_l, K)
                reg = reg_l[b].float().permute(1, 2, 0).reshape(-1, 4)     # (N_l, 4)

                keep_pos, keep_cls = torch.where(scores > conf_thresh)
                if keep_pos.numel() == 0:
                    continue

                cand_scores = scores[keep_pos, keep_cls]
                if pre_nms_topk > 0 and cand_scores.numel() > pre_nms_topk:
                    topk_scores, topk_idx = torch.topk(cand_scores, k=pre_nms_topk)
                    keep_pos = keep_pos[topk_idx]
                    keep_cls = keep_cls[topk_idx]
                    cand_scores = topk_scores

                sel_locs = locs[keep_pos]
                sel_reg = reg[keep_pos]
                x1 = (sel_locs[:, 0] - sel_reg[:, 0]).clamp(0.0, float(w_img))
                y1 = (sel_locs[:, 1] - sel_reg[:, 1]).clamp(0.0, float(h_img))
                x2 = (sel_locs[:, 0] + sel_reg[:, 2]).clamp(0.0, float(w_img))
                y2 = (sel_locs[:, 1] + sel_reg[:, 3]).clamp(0.0, float(h_img))

                boxes = torch.stack([x1, y1, x2, y2], dim=-1)
                valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                if not bool(valid.any()):
                    continue

                all_boxes.append(boxes[valid])
                all_scores.append(cand_scores[valid])
                all_labels.append(keep_cls[valid])

            if not all_boxes:
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                        "scores": torch.zeros((0,), dtype=torch.float32, device=device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=device),
                    }
                )
                continue

            cat_boxes = torch.cat(all_boxes, dim=0)
            cat_scores = torch.cat(all_scores, dim=0)
            cat_labels = torch.cat(all_labels, dim=0)

            if pre_nms_topk > 0 and cat_scores.numel() > pre_nms_topk:
                topk_scores, topk_idx = torch.topk(cat_scores, k=pre_nms_topk)
                cat_boxes = cat_boxes[topk_idx]
                cat_scores = topk_scores
                cat_labels = cat_labels[topk_idx]

            keep = batched_nms(cat_boxes, cat_scores, cat_labels, nms_iou_thresh)[:max_det]
            results.append(
                {
                    "boxes": cat_boxes[keep],
                    "scores": cat_scores[keep],
                    "labels": cat_labels[keep],
                }
            )
        return results
