# -*- coding: utf-8 -*-
"""Image-level classification metrics (Acc, Macro-F1, ROC-AUC, binary AP & operating rates)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch


class ClassificationMeter:
    """Accumulates logits & targets over an evaluation split and computes full cls metrics."""

    def __init__(self, cls_mode: str = "multilabel", num_classes: int = 3) -> None:
        self.cls_mode = cls_mode.strip().lower()
        self.num_classes = int(num_classes)
        self._logits: List[np.ndarray] = []
        self._targets: List[np.ndarray] = []

    def reset(self) -> None:
        self._logits.clear()
        self._targets.clear()

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        self._logits.append(logits.detach().float().cpu().numpy())
        self._targets.append(targets.detach().cpu().numpy())

    def compute(self) -> Dict[str, float]:
        if not self._logits:
            return {"acc": 0.0, "macro_f1": 0.0, "roc_auc": 0.0}

        logits = np.concatenate(self._logits, axis=0)
        targets = np.concatenate(self._targets, axis=0)

        if self.cls_mode == "binary":
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -60.0, 60.0)))
            y = (targets.reshape(-1) > 0.5).astype(np.int64)
            preds = (probs >= 0.5).astype(np.int64)

            acc = float(accuracy_score(y, preds))
            macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
            if len(np.unique(y)) >= 2:
                roc_auc = float(roc_auc_score(y, probs))
                ap = float(average_precision_score(y, probs))
                pos_scores = probs[y == 1]
                neg_scores = probs[y == 0]
                thr_99 = float(np.quantile(pos_scores, 0.01)) if pos_scores.size > 0 else 0.5
                fpr_at_99_recall = float((neg_scores >= thr_99).mean()) if neg_scores.size > 0 else 0.0
                fnr_at_05 = float((pos_scores < 0.5).mean()) if pos_scores.size > 0 else 0.0
            else:
                roc_auc, ap, fpr_at_99_recall, fnr_at_05 = 0.0, 0.0, 0.0, 0.0

            return {
                "acc": acc,
                "macro_f1": macro_f1,
                "roc_auc": roc_auc,
                "ap": ap,
                "fpr_at_99_recall": fpr_at_99_recall,
                "fnr_at_05": fnr_at_05,
            }

        if self.cls_mode == "multilabel":
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
            y = (targets > 0.5).astype(np.int64)
            preds = (probs >= 0.5).astype(np.int64)

            subset_acc = float((preds == y).all(axis=1).mean())
            elem_acc = float((preds == y).mean())
            macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))

            aucs: List[float] = []
            for c in range(y.shape[1]):
                if len(np.unique(y[:, c])) >= 2:
                    aucs.append(float(roc_auc_score(y[:, c], probs[:, c])))
            roc_auc = float(np.mean(aucs)) if aucs else 0.0

            return {
                "acc": subset_acc,
                "elem_acc": elem_acc,
                "macro_f1": macro_f1,
                "roc_auc": roc_auc,
            }

        # Multiclass single-label
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_l = np.exp(np.clip(shifted, -60.0, 0.0))
        probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)
        y = targets.reshape(-1).astype(np.int64)
        preds = probs.argmax(axis=1)

        acc = float(accuracy_score(y, preds))
        macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))

        aucs = []
        for c in range(probs.shape[1]):
            y_bin = (y == c).astype(np.int64)
            if len(np.unique(y_bin)) >= 2:
                aucs.append(float(roc_auc_score(y_bin, probs[:, c])))
        roc_auc = float(np.mean(aucs)) if aucs else 0.0

        return {
            "acc": acc,
            "macro_f1": macro_f1,
            "roc_auc": roc_auc,
        }
