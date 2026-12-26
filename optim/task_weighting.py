# -*- coding: utf-8 -*-
"""Task weighting strategies: Innovation 2 UDW + Equal, UW, DWA, and GradNorm baselines."""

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
        if self.init_losses is None and active:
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
    ) -> None:
        """Perform one GradNorm weight update using gradient norms wrt last shared backbone stage."""
        active_indices = [idx for idx, t in enumerate(self.tasks) if t in raw_losses]
        if len(active_indices) < 2 or not shared_last_params:
            return

        if self.init_losses is None:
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
    method = str(w_cfg.get("method", "udw")).strip().lower()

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
    if method == "udw":
        return UncertaintyDifficultyWeighter(
            tasks=tasks,
            temperature=float(w_cfg.get("temperature", 2.0)),
            ema_alpha=float(w_cfg.get("ema_alpha", 0.8)),
            min_log_var=float(w_cfg.get("min_log_var", -4.0)),
            max_log_var=float(w_cfg.get("max_log_var", 4.0)),
        )
    if method == "gradnorm":
        return GradNormWeighter(
            tasks=tasks,
            alpha=float(w_cfg.get("alpha", 1.5)),
            lr=float(w_cfg.get("lr", 0.025)),
        )
    raise ValueError(f"Unsupported weighting method '{method}'. Choose from: equal, uw, dwa, udw, gradnorm")
