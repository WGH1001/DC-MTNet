# -*- coding: utf-8 -*-
"""Task weighting strategies: Innovation 2 RPW + Equal, UW, DWA, and GradNorm baselines."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class BaseTaskWeighter(nn.Module):
    """Unified interface for multi-task loss weighting strategies."""

    method_name: str = "base"

    def __init__(self, tasks: Sequence[str]) -> None:
        super().__init__()
        self.tasks: List[str] = [t.strip().lower() for t in tasks]

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        raise NotImplementedError

    def on_epoch_end(self, epoch_mean_losses: Dict[str, float]) -> None:
        """Hook called at the end of each training epoch with mean raw task losses."""

    def observe_step(
        self,
        raw_losses: Dict[str, torch.Tensor],
        loss_logs: Optional[Dict[str, float]] = None,
    ) -> None:
        """Optional per-step hook for positive-batch scale anchoring."""

    def get_weight_logs(self) -> Dict[str, float]:
        return {}


class EqualWeighter(BaseTaskWeighter):
    """Static equal (or fixed custom) task weighting baseline."""

    method_name = "equal"

    def __init__(self, tasks: Sequence[str], static_weights: Optional[Dict[str, float]] = None) -> None:
        super().__init__(tasks)
        self.static_weights: Dict[str, float] = {
            t: float((static_weights or {}).get(t, 1.0)) for t in self.tasks
        }

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        weighted = {t: raw_losses[t].float() * self.static_weights[t] for t in self.tasks if t in raw_losses}
        return weighted, self.get_weight_logs()

    def get_weight_logs(self) -> Dict[str, float]:
        return {f"w_{t}": self.static_weights[t] for t in self.tasks}


class UncertaintyWeighter(BaseTaskWeighter):
    """Homoscedastic Uncertainty Weighting baseline (Kendall et al., CVPR 2018)."""

    method_name = "uw"

    def __init__(
        self,
        tasks: Sequence[str],
        min_log_var: float = -4.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__(tasks)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_vars = nn.ParameterDict({t: nn.Parameter(torch.zeros((), dtype=torch.float32)) for t in self.tasks})

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        weighted: Dict[str, torch.Tensor] = {}
        logs: Dict[str, float] = {}
        for t in self.tasks:
            if t not in raw_losses:
                continue
            s_clip = self.log_vars[t].clamp(self.min_log_var, self.max_log_var)
            weighted[t] = 0.5 * torch.exp(-s_clip) * raw_losses[t].float() + 0.5 * s_clip
            logs[f"s_{t}"] = float(s_clip.detach().item())
            logs[f"w_{t}"] = float((0.5 * torch.exp(-s_clip)).detach().item())
        return weighted, logs

    def get_weight_logs(self) -> Dict[str, float]:
        logs: Dict[str, float] = {}
        for t in self.tasks:
            s_clip = float(self.log_vars[t].detach().clamp(self.min_log_var, self.max_log_var).item())
            logs[f"s_{t}"] = s_clip
            logs[f"w_{t}"] = 0.5 * math.exp(-s_clip)
        return logs


class DynamicWeightAverage(BaseTaskWeighter):
    """Dynamic Weight Average baseline (Liu et al., CVPR 2019)."""

    method_name = "dwa"

    def __init__(
        self,
        tasks: Sequence[str],
        temperature: float = 2.0,
        ema_alpha: float = 0.8,
    ) -> None:
        super().__init__(tasks)
        self.temperature = float(temperature)
        self.ema_alpha = float(ema_alpha)
        self.register_buffer("task_weights", torch.ones(len(self.tasks), dtype=torch.float32))
        self.loss_history: Dict[str, List[float]] = {t: [] for t in self.tasks}

    def get_extra_state(self) -> Dict[str, Any]:
        return {"loss_history": {k: list(v) for k, v in self.loss_history.items()}}

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        hist = state.get("loss_history", {}) if isinstance(state, dict) else {}
        self.loss_history = {t: [float(x) for x in hist.get(t, [])] for t in self.tasks}

    def on_epoch_end(self, epoch_mean_losses: Dict[str, float]) -> None:
        for t in self.tasks:
            if t not in epoch_mean_losses:
                continue
            val = float(epoch_mean_losses[t])
            if not math.isfinite(val):
                continue
            hist = self.loss_history[t]
            smoothed = val if not hist else (self.ema_alpha * val + (1.0 - self.ema_alpha) * hist[-1])
            hist.append(smoothed)

        if len(self.tasks) < 2 or any(len(self.loss_history[t]) < 2 for t in self.tasks):
            self.task_weights.fill_(1.0)
            return

        rates: List[float] = []
        for t in self.tasks:
            prev2 = self.loss_history[t][-2]
            prev1 = self.loss_history[t][-1]
            r = prev1 / max(prev2, 1e-8)
            r = max(0.1, min(10.0, r))
            rates.append(r / self.temperature)

        max_r = max(rates)
        exps = [math.exp(r - max_r) for r in rates]
        denom = sum(exps) + 1e-12
        k = float(len(self.tasks))
        for idx, e_val in enumerate(exps):
            self.task_weights[idx] = k * (e_val / denom)

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        weighted: Dict[str, torch.Tensor] = {}
        for idx, t in enumerate(self.tasks):
            if t in raw_losses:
                w_val = float(self.task_weights[idx].item())
                weighted[t] = raw_losses[t].float() * w_val
        return weighted, self.get_weight_logs()

    def get_weight_logs(self) -> Dict[str, float]:
        return {f"w_{t}": float(self.task_weights[idx].item()) for idx, t in enumerate(self.tasks)}


def _normalize_clamped_weights(
    raw_weights: Sequence[float],
    min_weight: float = 0.25,
    max_weight: float = 2.0,
) -> List[float]:
    """Normalize positive task weights to sum to K while strictly respecting [min_weight, max_weight]."""
    k = len(raw_weights)
    if k == 0:
        return []
    if k == 1:
        return [1.0]

    target_sum = float(k)
    lo = min(float(min_weight), 1.0)
    hi = max(float(max_weight), 1.0)
    vals = [max(float(w), 1e-12) for w in raw_weights]
    total = sum(vals)
    weights = [target_sum * (v / total) for v in vals] if total > 0.0 else [1.0] * k

    # Exact bounded-simplex projection via iterative active-set redistribution
    fixed: Dict[int, float] = {}
    for _ in range(k + 1):
        free_idx = [i for i in range(k) if i not in fixed]
        if not free_idx:
            break
        rem_sum = target_sum - sum(fixed.values())
        free_total = sum(weights[i] for i in free_idx)
        if free_total <= 1e-12:
            scaled = {i: rem_sum / float(len(free_idx)) for i in free_idx}
        else:
            scaled = {i: rem_sum * (weights[i] / free_total) for i in free_idx}

        newly_fixed = False
        for i, val in scaled.items():
            if val < lo - 1e-9:
                fixed[i] = lo
                newly_fixed = True
            elif val > hi + 1e-9:
                fixed[i] = hi
                newly_fixed = True
        if not newly_fixed:
            for i, val in scaled.items():
                weights[i] = val
            break
        for i, val in fixed.items():
            weights[i] = val

    return [min(hi, max(lo, float(w))) for w in weights]


class RelativeProgressWeighter(BaseTaskWeighter):
    """Phase 5 Innovation 2: Relative Progress Weighting (RPW).

    Replaces Kendall-based UDW (which inversely amplifies low-loss/overfitting tasks via exp(-s_t) = 1/L_t):
      1. Locks each task's initial scale anchor L_t^(0) as the mean over its first `anchor_steps`
         valid positive-foreground steps (ignoring all-negative batches when `det` is active).
      2. Keeps equal weights (1.0) while anchoring is in progress.
      3. After anchoring, tracks normalized residual loss EMA:
             d_t(e) = EMA(L_t(e-1) / L_t^(0))
         and sets w_t(e) proportional to (d_t(e) + eps)^gamma, clamped to [min_weight, max_weight]
         and re-normalized so sum_t w_t(e) = K.
    Saturated/overfitting tasks (small d_t) naturally receive lower weight while slower/harder tasks
    retain higher focus.
    """

    method_name = "rpw"

    def __init__(
        self,
        tasks: Sequence[str],
        anchor_steps: int = 8,
        gamma: float = 1.0,
        ema_alpha: float = 0.7,
        min_weight: float = 0.25,
        max_weight: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(tasks)
        self.anchor_steps = max(1, int(anchor_steps))
        self.gamma = float(gamma)
        self.ema_alpha = float(ema_alpha)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.eps = float(eps)

        self.register_buffer("task_weights", torch.ones(len(self.tasks), dtype=torch.float32))
        self.init_losses: Dict[str, float] = {}
        self.anchor_sums: Dict[str, float] = {t: 0.0 for t in self.tasks}
        self.anchor_counts: Dict[str, int] = {t: 0 for t in self.tasks}
        self.epoch_valid_sums: Dict[str, float] = {t: 0.0 for t in self.tasks}
        self.epoch_valid_counts: Dict[str, int] = {t: 0 for t in self.tasks}
        self.ema_losses: Dict[str, float] = {}

    @property
    def betas(self) -> torch.Tensor:
        """Backward-compatible alias exposing current dynamic task weights."""
        return self.task_weights

    @property
    def is_anchored(self) -> bool:
        return all(t in self.init_losses for t in self.tasks)

    def get_extra_state(self) -> Dict[str, Any]:
        return {
            "init_losses": {k: float(v) for k, v in self.init_losses.items()},
            "anchor_sums": {k: float(v) for k, v in self.anchor_sums.items()},
            "anchor_counts": {k: int(v) for k, v in self.anchor_counts.items()},
            "epoch_valid_sums": {k: float(v) for k, v in self.epoch_valid_sums.items()},
            "epoch_valid_counts": {k: int(v) for k, v in self.epoch_valid_counts.items()},
            "ema_losses": {k: float(v) for k, v in self.ema_losses.items()},
        }

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.init_losses = {k: float(v) for k, v in (state.get("init_losses") or {}).items()}
        raw_sums = state.get("anchor_sums") or {}
        raw_cnts = state.get("anchor_counts") or {}
        raw_ep_sums = state.get("epoch_valid_sums") or {}
        raw_ep_cnts = state.get("epoch_valid_counts") or {}
        self.anchor_sums = {t: float(raw_sums.get(t, 0.0)) for t in self.tasks}
        self.anchor_counts = {t: int(raw_cnts.get(t, 0)) for t in self.tasks}
        self.epoch_valid_sums = {t: float(raw_ep_sums.get(t, 0.0)) for t in self.tasks}
        self.epoch_valid_counts = {t: int(raw_ep_cnts.get(t, 0)) for t in self.tasks}
        self.ema_losses = {k: float(v) for k, v in (state.get("ema_losses") or {}).items()}

    def observe_step(
        self,
        raw_losses: Dict[str, torch.Tensor],
        loss_logs: Optional[Dict[str, float]] = None,
    ) -> None:
        """Accumulate valid steps for both initial anchoring and same-distribution epoch averages.

        When ``det`` is active and ``det_num_pos <= 0`` (all-negative batch), only ``t == "det"``
        is skipped so ``cls`` and ``seg`` retain full-distribution statistics.
        """
        skip_det = (
            ("det" in self.tasks)
            and (loss_logs is not None)
            and ("det_num_pos" in loss_logs)
            and (float(loss_logs["det_num_pos"]) <= 0.0)
        )

        for t in self.tasks:
            if t == "det" and skip_det:
                continue
            if t not in raw_losses:
                continue
            val = float(raw_losses[t].detach().item())
            if not math.isfinite(val):
                continue
            if t not in self.init_losses and val > 0.0:
                self.anchor_sums[t] = self.anchor_sums.get(t, 0.0) + val
                self.anchor_counts[t] = self.anchor_counts.get(t, 0) + 1
                if self.anchor_counts[t] >= self.anchor_steps:
                    self.init_losses[t] = max(self.anchor_sums[t] / float(self.anchor_counts[t]), self.eps)
            self.epoch_valid_sums[t] = self.epoch_valid_sums.get(t, 0.0) + val
            self.epoch_valid_counts[t] = self.epoch_valid_counts.get(t, 0) + 1

    def on_epoch_end(self, epoch_mean_losses: Dict[str, float]) -> None:
        # Prefer same-distribution positive-batch epoch averages when available; fallback to argument
        effective_means: Dict[str, float] = {}
        for t in self.tasks:
            cnt = int(self.epoch_valid_counts.get(t, 0))
            if cnt > 0:
                effective_means[t] = self.epoch_valid_sums[t] / float(cnt)
            elif t in epoch_mean_losses:
                effective_means[t] = float(epoch_mean_losses[t])
        # Always clear per-epoch accumulators so prior epochs never bleed forward
        self.epoch_valid_sums = {t: 0.0 for t in self.tasks}
        self.epoch_valid_counts = {t: 0 for t in self.tasks}

        if len(self.tasks) < 2 or not self.is_anchored:
            self.task_weights.fill_(1.0)
            return

        for t in self.tasks:
            if t not in effective_means:
                continue
            val = float(effective_means[t])
            if not math.isfinite(val):
                continue
            norm_res = max(val, 0.0) / max(self.init_losses[t], self.eps)
            if t not in self.ema_losses:
                self.ema_losses[t] = norm_res
            else:
                self.ema_losses[t] = self.ema_alpha * norm_res + (1.0 - self.ema_alpha) * self.ema_losses[t]

        if any(t not in self.ema_losses for t in self.tasks):
            self.task_weights.fill_(1.0)
            return

        raw_w = [(max(self.ema_losses[t], 0.0) + self.eps) ** self.gamma for t in self.tasks]
        norm_w = _normalize_clamped_weights(raw_w, min_weight=self.min_weight, max_weight=self.max_weight)
        for idx, w_val in enumerate(norm_w):
            self.task_weights[idx] = float(w_val)

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        weighted: Dict[str, torch.Tensor] = {}
        for idx, t in enumerate(self.tasks):
            if t in raw_losses:
                w_val = float(self.task_weights[idx].detach().item())
                weighted[t] = raw_losses[t].float() * w_val
        return weighted, self.get_weight_logs()

    def get_weight_logs(self) -> Dict[str, float]:
        logs: Dict[str, float] = {}
        for idx, t in enumerate(self.tasks):
            logs[f"w_{t}"] = float(self.task_weights[idx].detach().item())
            if t in self.ema_losses:
                logs[f"rpw_d_{t}"] = float(self.ema_losses[t])
            if t in self.init_losses:
                logs[f"rpw_l0_{t}"] = float(self.init_losses[t])
        return logs


class UncertaintyDifficultyWeighter(BaseTaskWeighter):
    """Innovation 2: Uncertainty-Difficulty Collaborative Weighting (UDW).

    Corrected mathematically decoupled objective:
        L_UDW = sum_t beta_t(e) * (0.5 * exp(-s_t_clip) * L_t + 0.5 * s_t_clip)

    Keeping detached beta_t(e) strictly outside the parenthesis guarantees:
        d(L_UDW) / d(s_t) = 0  ==>  exp(s_t*) = L_t
    so s_t purely normalizes task loss scales without absorbing or cancelling beta_t(e).
    """

    method_name = "udw"

    def __init__(
        self,
        tasks: Sequence[str],
        temperature: float = 2.0,
        ema_alpha: float = 0.8,
        min_log_var: float = -4.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__(tasks)
        self.temperature = float(temperature)
        self.ema_alpha = float(ema_alpha)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_vars = nn.ParameterDict({t: nn.Parameter(torch.zeros((), dtype=torch.float32)) for t in self.tasks})
        self.register_buffer("betas", torch.ones(len(self.tasks), dtype=torch.float32))
        self.loss_history: Dict[str, List[float]] = {t: [] for t in self.tasks}

    def get_extra_state(self) -> Dict[str, Any]:
        return {"loss_history": {k: list(v) for k, v in self.loss_history.items()}}

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        hist = state.get("loss_history", {}) if isinstance(state, dict) else {}
        self.loss_history = {t: [float(x) for x in hist.get(t, [])] for t in self.tasks}

    def on_epoch_end(self, epoch_mean_losses: Dict[str, float]) -> None:
        for t in self.tasks:
            if t not in epoch_mean_losses:
                continue
            val = float(epoch_mean_losses[t])
            if not math.isfinite(val):
                continue
            hist = self.loss_history[t]
            smoothed = val if not hist else (self.ema_alpha * val + (1.0 - self.ema_alpha) * hist[-1])
            hist.append(smoothed)

        if len(self.tasks) < 2 or any(len(self.loss_history[t]) < 2 for t in self.tasks):
            self.betas.fill_(1.0)
            return

        rates: List[float] = []
        for t in self.tasks:
            prev2 = self.loss_history[t][-2]
            prev1 = self.loss_history[t][-1]
            r = prev1 / max(prev2, 1e-8)
            r = max(0.1, min(10.0, r))
            rates.append(r / self.temperature)

        max_r = max(rates)
        exps = [math.exp(r - max_r) for r in rates]
        denom = sum(exps) + 1e-12
        k = float(len(self.tasks))
        for idx, e_val in enumerate(exps):
            self.betas[idx] = k * (e_val / denom)

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        weighted: Dict[str, torch.Tensor] = {}
        logs: Dict[str, float] = {}
        for idx, t in enumerate(self.tasks):
            if t not in raw_losses:
                continue
            s_clip = self.log_vars[t].clamp(self.min_log_var, self.max_log_var)
            # Strictly detached outer beta_t(e) prevents s_t from absorbing beta_t(e)
            beta_val = float(self.betas[idx].detach().item())
            weighted[t] = beta_val * (0.5 * torch.exp(-s_clip) * raw_losses[t].float() + 0.5 * s_clip)
            s_val = float(s_clip.detach().item())
            logs[f"s_{t}"] = s_val
            logs[f"beta_{t}"] = beta_val
            logs[f"w_{t}"] = 0.5 * beta_val * math.exp(-s_val)
        return weighted, logs

    def get_weight_logs(self) -> Dict[str, float]:
        logs: Dict[str, float] = {}
        for idx, t in enumerate(self.tasks):
            s_val = float(self.log_vars[t].detach().clamp(self.min_log_var, self.max_log_var).item())
            beta_val = float(self.betas[idx].detach().item())
            logs[f"s_{t}"] = s_val
            logs[f"beta_{t}"] = beta_val
            logs[f"w_{t}"] = 0.5 * beta_val * math.exp(-s_val)
        return logs


class GradNormWeighter(BaseTaskWeighter):
    """GradNorm baseline (Chen et al., ICML 2018) balancing shared last-stage gradient norms."""

    method_name = "gradnorm"

    def __init__(
        self,
        tasks: Sequence[str],
        alpha: float = 1.5,
        lr: float = 0.025,
    ) -> None:
        super().__init__(tasks)
        self.alpha = float(alpha)
        self.gradnorm_lr = float(lr)
        self.task_weights = nn.Parameter(torch.ones(len(self.tasks), dtype=torch.float32))
        self.init_losses: Optional[Dict[str, float]] = None

    def get_extra_state(self) -> Dict[str, Any]:
        return {"init_losses": dict(self.init_losses) if self.init_losses is not None else None}

    def set_extra_state(self, state: Dict[str, Any]) -> None:
        if isinstance(state, dict) and state.get("init_losses") is not None:
            self.init_losses = {k: float(v) for k, v in state["init_losses"].items()}
        else:
            self.init_losses = None

    def compute_weighted_losses(
        self, raw_losses: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        active = [t for t in self.tasks if t in raw_losses]
        # Avoid prematurely locking init_losses when det is active; update_weights handles positive-step init
        if self.init_losses is None and active and ("det" not in self.tasks):
            self.init_losses = {
                t: max(float(raw_losses[t].detach().item()), 1e-6) for t in active
            }

        weighted: Dict[str, torch.Tensor] = {}
        for idx, t in enumerate(self.tasks):
            if t in raw_losses:
                # Detach weight for model backward; GradNorm updates self.task_weights in update_weights()
                w_val = float(self.task_weights[idx].detach().clamp(min=0.05).item())
                weighted[t] = raw_losses[t].float() * w_val
        return weighted, self.get_weight_logs()

    def update_weights(
        self,
        raw_losses: Dict[str, torch.Tensor],
        shared_last_params: Sequence[nn.Parameter],
        scaler: Optional[torch.amp.GradScaler] = None,
        has_det_pos: bool = True,
    ) -> None:
        """Perform one GradNorm weight update using gradient norms wrt last shared backbone stage."""
        active_indices = [idx for idx, t in enumerate(self.tasks) if t in raw_losses]
        if len(active_indices) < 2 or not shared_last_params:
            return

        if self.init_losses is None:
            # Skip locking init_losses on all-negative batches when detection is active
            if "det" in self.tasks and not bool(has_det_pos):
                return
            self.init_losses = {
                self.tasks[idx]: max(float(raw_losses[self.tasks[idx]].detach().item()), 1e-6)
                for idx in active_indices
            }

        grad_norms: List[torch.Tensor] = []
        rel_losses: List[float] = []
        valid_params = [p for p in shared_last_params if p.requires_grad]
        if not valid_params:
            return

        use_scaler = scaler is not None and scaler.is_enabled()
        inv_scale = (1.0 / max(float(scaler.get_scale()), 1e-12)) if use_scaler else 1.0

        for idx in active_indices:
            t = self.tasks[idx]
            w_t = self.task_weights[idx].clamp(min=0.05)
            l_t = raw_losses[t].float()
            # Linearity identity: ||grad_W(w_t * L_t)||_2 = w_t * ||grad_W(L_t)||_2
            # Avoids second-order autograd graph & preserves L_t graph for main backward.
            # Under FP16 AMP, differentiate scaler.scale(l_t) and divide by scale to prevent underflow.
            loss_for_grad = scaler.scale(l_t) if use_scaler else l_t
            grads = torch.autograd.grad(
                loss_for_grad,
                valid_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )
            sq_sum = 0.0
            for g in grads:
                if g is not None:
                    g_unscaled = g.detach().float() * inv_scale if use_scaler else g.detach().float()
                    sq_sum += float(g_unscaled.pow(2).sum().item())
            raw_norm = math.sqrt(sq_sum + 1e-12)
            if not math.isfinite(raw_norm):
                return
            grad_norms.append(w_t * raw_norm)
            rel_losses.append(float(l_t.detach().item()) / max(self.init_losses.get(t, 1.0), 1e-6))

        norms_t = torch.stack(grad_norms)
        mean_norm = norms_t.mean().detach()
        mean_rel = sum(rel_losses) / max(len(rel_losses), 1)
        inv_rates = torch.tensor(
            [(r / max(mean_rel, 1e-8)) ** self.alpha for r in rel_losses],
            device=norms_t.device,
            dtype=torch.float32,
        )
        targets = mean_norm * inv_rates
        l_grad = torch.abs(norms_t - targets).sum()

        w_grad = torch.autograd.grad(l_grad, self.task_weights, retain_graph=False, allow_unused=True)[0]
        if w_grad is not None and bool(torch.isfinite(w_grad).all()):
            with torch.no_grad():
                self.task_weights.sub_(self.gradnorm_lr * w_grad)
                self.task_weights.clamp_(min=0.05)
                renorm = float(len(self.tasks)) / float(self.task_weights.sum().item() + 1e-12)
                self.task_weights.mul_(renorm)

    def get_weight_logs(self) -> Dict[str, float]:
        return {f"w_{t}": float(self.task_weights[idx].detach().item()) for idx, t in enumerate(self.tasks)}


def build_task_weighter(cfg: Dict[str, Any], tasks: Sequence[str]) -> BaseTaskWeighter:
    """Instantiate task weighting module from resolved YAML config."""
    opt_cfg = cfg.get("optim", {})
    w_cfg = opt_cfg.get("weighting", {})
    method = str(w_cfg.get("method", "rpw")).strip().lower()

    if len(tasks) <= 1 or method == "equal":
        return EqualWeighter(tasks=tasks, static_weights=w_cfg.get("static_weights"))
    if method == "uw":
        return UncertaintyWeighter(
            tasks=tasks,
            min_log_var=float(w_cfg.get("min_log_var", -4.0)),
            max_log_var=float(w_cfg.get("max_log_var", 4.0)),
        )
    if method == "dwa":
        return DynamicWeightAverage(
            tasks=tasks,
            temperature=float(w_cfg.get("temperature", 2.0)),
            ema_alpha=float(w_cfg.get("ema_alpha", 0.8)),
        )
    if method in ("rpw", "udw"):
        return RelativeProgressWeighter(
            tasks=tasks,
            anchor_steps=int(w_cfg.get("anchor_steps", 8)),
            gamma=float(w_cfg.get("gamma", 1.0)),
            ema_alpha=float(w_cfg.get("ema_alpha", 0.7)),
            min_weight=float(w_cfg.get("min_weight", 0.25)),
            max_weight=float(w_cfg.get("max_weight", 2.0)),
        )
    if method == "gradnorm":
        return GradNormWeighter(
            tasks=tasks,
            alpha=float(w_cfg.get("alpha", 1.5)),
            lr=float(w_cfg.get("lr", 0.025)),
        )
    raise ValueError(
        f"Unsupported weighting method '{method}'. Choose from: equal, uw, dwa, rpw, udw, gradnorm"
    )
