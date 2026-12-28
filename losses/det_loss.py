# -*- coding: utf-8 -*-
"""Anchor-free FCOS-lite detection loss (Focal + CIoU + Center-ness) safe for N_pos == 0 batches."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads.fcos_head import FCOSLiteHead


def compute_ciou_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute element-wise Complete IoU (CIoU) loss in [0, 2] for boxes [x1, y1, x2, y2]."""
    pb = pred_boxes.float()
    tb = target_boxes.float()

    inter_x1 = torch.maximum(pb[:, 0], tb[:, 0])
    inter_y1 = torch.maximum(pb[:, 1], tb[:, 1])
    inter_x2 = torch.minimum(pb[:, 2], tb[:, 2])
    inter_y2 = torch.minimum(pb[:, 3], tb[:, 3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    pw = (pb[:, 2] - pb[:, 0]).clamp(min=eps)
    ph = (pb[:, 3] - pb[:, 1]).clamp(min=eps)
    tw = (tb[:, 2] - tb[:, 0]).clamp(min=eps)
    th = (tb[:, 3] - tb[:, 1]).clamp(min=eps)

    union = pw * ph + tw * th - inter_area + eps
    iou = (inter_area / union).clamp(0.0, 1.0)

    # Center distance squared
    pcx = 0.5 * (pb[:, 0] + pb[:, 2])
    pcy = 0.5 * (pb[:, 1] + pb[:, 3])
    tcx = 0.5 * (tb[:, 0] + tb[:, 2])
    tcy = 0.5 * (tb[:, 1] + tb[:, 3])
    rho2 = (pcx - tcx).pow(2) + (pcy - tcy).pow(2)

    # Smallest enclosing box diagonal squared
    enc_x1 = torch.minimum(pb[:, 0], tb[:, 0])
    enc_y1 = torch.minimum(pb[:, 1], tb[:, 1])
    enc_x2 = torch.maximum(pb[:, 2], tb[:, 2])
    enc_y2 = torch.maximum(pb[:, 3], tb[:, 3])
    c2 = (enc_x2 - enc_x1).clamp(min=eps).pow(2) + (enc_y2 - enc_y1).clamp(min=eps).pow(2) + eps

    # Aspect ratio consistency term
    v = (4.0 / (math.pi * math.pi)) * (torch.atan(tw / th) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    ciou = (iou - rho2 / c2 - alpha * v).clamp(-1.0, 1.0)
    return 1.0 - ciou


class FCOSDetectionLoss(nn.Module):
    """FCOS-lite Focal + CIoU + Center-ness loss with strict N_pos == 0 zero-NaN protection."""

    def __init__(
        self,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        ctr_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.cls_weight = float(cls_weight)
        self.reg_weight = float(reg_weight)
        self.ctr_weight = float(ctr_weight)
        self.register_buffer("_ema_num_pos", torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        det_outputs: Dict[str, Any],
        fcos_head: FCOSLiteHead,
        gt_boxes_list: Sequence[torch.Tensor],
        gt_labels_list: Sequence[torch.Tensor],
        gt_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        cls_logits_list = det_outputs["cls_logits"]
        reg_preds_list = det_outputs["reg_preds"]
        ctr_logits_list = det_outputs["ctr_logits"]

        device = cls_logits_list[0].device
        batch_size = cls_logits_list[0].shape[0]
        num_classes = cls_logits_list[0].shape[1]

        level_shapes = [(t.shape[2], t.shape[3]) for t in cls_logits_list]
        locations = fcos_head.compute_locations(level_shapes, device=device)
        assigned = fcos_head.assign_targets(
            locations=locations,
            gt_boxes_list=gt_boxes_list,
            gt_labels_list=gt_labels_list,
            gt_masks=gt_masks,
        )

        # Flatten multi-level predictions strictly in float32 -> (B, N_total, *)
        cls_flat = torch.cat(
            [t.float().permute(0, 2, 3, 1).reshape(batch_size, -1, num_classes) for t in cls_logits_list],
            dim=1,
        )
        reg_flat = torch.cat(
            [t.float().permute(0, 2, 3, 1).reshape(batch_size, -1, 4) for t in reg_preds_list],
            dim=1,
        )
        ctr_flat = torch.cat(
            [t.float().permute(0, 2, 3, 1).reshape(batch_size, -1) for t in ctr_logits_list],
            dim=1,
        )

        pos_mask = assigned["pos_mask"]  # (B, N_total)
        cls_targets = assigned["cls_targets"]  # (B, N_total), -1 for background
        reg_targets = assigned["reg_targets"]  # (B, N_total, 4)
        ctr_targets = assigned["ctr_targets"]  # (B, N_total)

        num_pos = int(pos_mask.sum().item())
        if num_pos > 0:
            if self.training:
                with torch.no_grad():
                    cur_ema = float(self._ema_num_pos.item())
                    new_ema = float(num_pos) if cur_ema <= 0.0 else (0.9 * cur_ema + 0.1 * float(num_pos))
                    self._ema_num_pos.fill_(new_ema)
            denom = float(num_pos)
        else:
            denom = max(float(self._ema_num_pos.item()), float(batch_size), 1.0)

        # 1. Sigmoid Focal Loss over all spatial locations (works cleanly even when num_pos == 0)
        cls_t_onehot = torch.zeros_like(cls_flat)
        if num_pos > 0:
            b_idx, n_idx = torch.where(pos_mask)
            fg_cls = cls_targets[b_idx, n_idx].clamp(0, num_classes - 1)
            cls_t_onehot[b_idx, n_idx, fg_cls] = 1.0

        bce = F.binary_cross_entropy_with_logits(cls_flat, cls_t_onehot, reduction="none")
        probs = torch.sigmoid(cls_flat)
        p_t = probs * cls_t_onehot + (1.0 - probs) * (1.0 - cls_t_onehot)
        alpha_t = self.focal_alpha * cls_t_onehot + (1.0 - self.focal_alpha) * (1.0 - cls_t_onehot)
        cls_loss = (alpha_t * (1.0 - p_t).pow(self.focal_gamma) * bce).sum() / denom

        # 2. CIoU regression & Center-ness loss (strictly graph-compatible 0.0 when num_pos == 0)
        if num_pos > 0:
            all_locs = torch.cat(locations, dim=0).unsqueeze(0).expand(batch_size, -1, -1)  # (B, N, 2)
            pos_locs = all_locs[pos_mask]          # (P, 2)
            pos_reg_pred = reg_flat[pos_mask]      # (P, 4)
            pos_reg_tgt = reg_targets[pos_mask]    # (P, 4)
            pos_ctr_pred = ctr_flat[pos_mask]      # (P,)
            pos_ctr_tgt = ctr_targets[pos_mask]    # (P,)

            pred_boxes = torch.stack(
                [
                    pos_locs[:, 0] - pos_reg_pred[:, 0],
                    pos_locs[:, 1] - pos_reg_pred[:, 1],
                    pos_locs[:, 0] + pos_reg_pred[:, 2],
                    pos_locs[:, 1] + pos_reg_pred[:, 3],
                ],
                dim=-1,
            )
            tgt_boxes = torch.stack(
                [
                    pos_locs[:, 0] - pos_reg_tgt[:, 0],
                    pos_locs[:, 1] - pos_reg_tgt[:, 1],
                    pos_locs[:, 0] + pos_reg_tgt[:, 2],
                    pos_locs[:, 1] + pos_reg_tgt[:, 3],
                ],
                dim=-1,
            )
            ciou_vec = compute_ciou_loss(pred_boxes, tgt_boxes)
            ctr_weight_sum = pos_ctr_tgt.sum().clamp(min=1e-6)
            reg_loss = (ciou_vec * pos_ctr_tgt).sum() / ctr_weight_sum
            ctr_loss = F.binary_cross_entropy_with_logits(pos_ctr_pred, pos_ctr_tgt, reduction="sum") / denom
        else:
            # All-negative batch: return graph-connected zero tensors so all head params remain in graph
            reg_loss = reg_flat.sum() * 0.0
            ctr_loss = ctr_flat.sum() * 0.0

        total = self.cls_weight * cls_loss + self.reg_weight * reg_loss + self.ctr_weight * ctr_loss
        return total, {
            "det_loss": float(total.detach().item()),
            "det_cls": float(cls_loss.detach().item()),
            "det_reg": float(reg_loss.detach().item()),
            "det_ctr": float(ctr_loss.detach().item()),
            "det_num_pos": float(num_pos),
        }
