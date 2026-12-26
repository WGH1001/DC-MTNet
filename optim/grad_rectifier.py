# -*- coding: utf-8 -*-
"""Gradient conflict rectification: Innovation 2 LCGR + PCGrad & CAGrad baselines.

Guarantees:
- Only the first (len(tasks) - 1) tasks set retain_graph=True; the final task releases activations immediately.
- L_orth depends strictly on adapter W_up weights and runs independently with zero backbone grad pollution.
- Native grad_accum_steps >= 1 support: accumulates per-task shared backbone stage gradients across
  micro-batches and executes rectification ONCE at the optimizer step boundary.
- Near-zero norm (< 1e-8) skips projection cleanly.
- Non-finite (NaN/Inf) gradients bypass projection and are written back unchanged so PyTorch AMP
  GradScaler(init_scale=1024.0) detects overflow, skips optimizer.step(), and backs off safely.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn

from models.backbones.base import STAGE_NAMES

NORM_EPS: float = 1e-8


def _flatten_param_grads(params: Sequence[nn.Parameter], device: torch.device) -> torch.Tensor:
    """Flatten .grad tensors of a parameter group into a single 1D float32 vector."""
    if not params:
        return torch.zeros(0, device=device, dtype=torch.float32)
    chunks: List[torch.Tensor] = []
    for p in params:
        if p.grad is None:
            chunks.append(torch.zeros(p.numel(), device=device, dtype=torch.float32))
        else:
            chunks.append(p.grad.detach().float().reshape(-1))
    return torch.cat(chunks, dim=0)


def _scatter_param_grads(params: Sequence[nn.Parameter], flat_grad: torch.Tensor) -> None:
    """Scatter a 1D float32 gradient vector back into each parameter's .grad tensor."""
    offset = 0
    for p in params:
        n = p.numel()
        chunk = flat_grad[offset : offset + n].view_as(p).to(device=p.device, dtype=p.dtype)
        if p.grad is None:
            p.grad = chunk.clone()
        else:
            p.grad.copy_(chunk)
        offset += n


def _clear_param_grads(params: Sequence[nn.Parameter]) -> None:
    for p in params:
        p.grad = None


def _compute_pairwise_stage_stats(
    stage_grads: Dict[str, torch.Tensor],
    task_names: Sequence[str],
    stage_name: str,
) -> Dict[str, float]:
    """Compute pairwise raw gradient cosine similarities and conflict flags for one stage."""
    stats: Dict[str, float] = {}
    for i in range(len(task_names)):
        ti = task_names[i]
        gi = stage_grads[ti]
        ni = float(torch.linalg.vector_norm(gi).item())
        for j in range(i + 1, len(task_names)):
            tj = task_names[j]
            gj = stage_grads[tj]
            nj = float(torch.linalg.vector_norm(gj).item())
            pair_key = f"{stage_name}_{ti}_{tj}"
            if ni < NORM_EPS or nj < NORM_EPS or not math.isfinite(ni) or not math.isfinite(nj):
                continue
            dot = float(torch.dot(gi, gj).item())
            cos = max(-1.0, min(1.0, dot / (ni * nj + 1e-12)))
            stats[f"cos_{pair_key}"] = cos
            stats[f"conflict_{pair_key}"] = 1.0 if cos < 0.0 else 0.0
    return stats


def _solve_cagrad_weights(gg_norm: np.ndarray, c: float) -> np.ndarray:
    """Solve CAGrad simplex QP (Liu et al., NeurIPS 2021) for K tasks."""
    k = gg_norm.shape[0]
    g0_norm_sq = float(gg_norm.mean())
    if g0_norm_sq <= 1e-12:
        return np.full(k, 1.0 / k, dtype=np.float64)

    phi0_sqrt = c * math.sqrt(g0_norm_sq)
    g0_vec = gg_norm.mean(axis=1)  # <g_i, g_0>

    def obj(w: np.ndarray) -> float:
        gw_sq = float(w @ gg_norm @ w)
        return float(w @ g0_vec + phi0_sqrt * math.sqrt(max(gw_sq, 1e-12)))

    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    bounds = [(0.0, 1.0)] * k
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x, 0.0, 1.0)
        s = float(w.sum())
        if s > 1e-12:
            return w / s
    return w0


class BaseGradRectifier:
    """Base multi-task gradient backward & rectification orchestrator."""

    method_name: str = "none"

    def __init__(
        self,
        tasks: Sequence[str],
        log_grad_conflicts: bool = False,
        seed: int = 42,
    ) -> None:
        self.tasks: List[str] = [t.strip().lower() for t in tasks]
        self.log_grad_conflicts = bool(log_grad_conflicts)
        self._rng = random.Random(int(seed))
        self._accum_stage_grads: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        self._accum_micro_count: int = 0

    def reset_accumulation(self) -> None:
        self._accum_stage_grads = None
        self._accum_micro_count = 0

    def state_dict(self) -> Dict[str, Any]:
        """Serialize rectifier RNG state for lossless --resume."""
        return {"rng_state": self._rng.getstate()}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore rectifier RNG state on --resume."""
        if isinstance(state, dict) and "rng_state" in state:
            self._rng.setstate(state["rng_state"])

    @property
    def needs_per_task_backward(self) -> bool:
        return len(self.tasks) >= 2 and (self.method_name != "none" or self.log_grad_conflicts)

    def _rectify_and_write_backbone(
        self,
        stage_params: Dict[str, List[nn.Parameter]],
        accum_grads: Dict[str, Dict[str, torch.Tensor]],
        active_tasks: List[str],
    ) -> Dict[str, float]:
        """Default 'none' strategy: log Stage 1-4 cosine stats and write raw sum unmodified."""
        stats: Dict[str, float] = {}
        for st in STAGE_NAMES:
            params_st = stage_params[st]
            if not params_st:
                continue
            per_t = {t: accum_grads[t][st] for t in active_tasks}
            if all(bool(torch.isfinite(g).all()) for g in per_t.values()):
                stats.update(_compute_pairwise_stage_stats(per_t, active_tasks, st))
            else:
                stats[f"nonfinite_{st}"] = 1.0
            final_g = torch.stack([per_t[t] for t in active_tasks], dim=0).sum(dim=0)
            _scatter_param_grads(params_st, final_g)
        return stats

    def backward_and_rectify(
        self,
        model: nn.Module,
        weighted_losses: Dict[str, torch.Tensor],
        l_orth: Optional[torch.Tensor],
        orth_weight: float,
        scaler: torch.amp.GradScaler,
        accum_divisor: int = 1,
        is_step_boundary: bool = True,
    ) -> Dict[str, float]:
        """Execute task backward pass(es), L_orth backward, and boundary gradient rectification."""
        active_tasks = [t for t in self.tasks if t in weighted_losses]
        if not active_tasks:
            return {}

        div = float(max(1, int(accum_divisor)))

        # Fast joint backward when single-task or plain 'none' without gradient conflict logging
        if not self.needs_per_task_backward or len(active_tasks) < 2:
            total = sum(weighted_losses[t] for t in active_tasks)
            if l_orth is not None and orth_weight > 0.0 and l_orth.requires_grad:
                total = total + float(orth_weight) * l_orth
            scaler.scale(total / div).backward()
            return {}

        stage_params = model.get_backbone_stage_params(trainable_only=True)
        all_backbone_params = [p for st in STAGE_NAMES for p in stage_params[st]]
        if not all_backbone_params:
            total = sum(weighted_losses[t] for t in active_tasks)
            if l_orth is not None and orth_weight > 0.0 and l_orth.requires_grad:
                total = total + float(orth_weight) * l_orth
            scaler.scale(total / div).backward()
            return {}

        grad_device = all_backbone_params[0].device
        if self._accum_stage_grads is None:
            self._accum_stage_grads = {t: {} for t in active_tasks}
            self._accum_micro_count = 0

        # Ensure shared backbone grads are cleared before per-task capture
        _clear_param_grads(all_backbone_params)

        # Strictly release activation graph on the final task (retain_graph=False)
        num_tasks = len(active_tasks)
        for idx, t in enumerate(active_tasks):
            retain = idx < (num_tasks - 1)
            scaler.scale(weighted_losses[t] / div).backward(retain_graph=retain)

            for st in STAGE_NAMES:
                g_flat = _flatten_param_grads(stage_params[st], device=grad_device)
                if st not in self._accum_stage_grads[t]:
                    self._accum_stage_grads[t][st] = g_flat
                else:
                    self._accum_stage_grads[t][st] = self._accum_stage_grads[t][st] + g_flat

            # Clear ONLY shared backbone grads; task-specific params keep accumulating naturally
            _clear_param_grads(all_backbone_params)

        # L_orth depends strictly on adapter W_up weights -> independent backward, zero backbone grad
        if l_orth is not None and orth_weight > 0.0 and l_orth.requires_grad:
            scaler.scale((float(orth_weight) * l_orth) / div).backward()

        self._accum_micro_count += 1

        if not is_step_boundary:
            return {}

        # Step boundary: rectify accumulated full-batch task gradients and write back to backbone
        accum_snapshot = self._accum_stage_grads
        self.reset_accumulation()
        return self._rectify_and_write_backbone(stage_params, accum_snapshot, active_tasks)


class LayerwiseGradRectifier(BaseGradRectifier):
    """Innovation 2: Layer-wise Conflict-Aware Magnitude-Preserving Gradient Rectifier (LCGR)."""

    method_name = "lcgr"

    def __init__(
        self,
        tasks: Sequence[str],
        conflict_thresh: float = 0.0,
        use_magnitude_preserving: bool = True,
        max_scale: float = 2.0,
        seed: int = 42,
    ) -> None:
        super().__init__(tasks=tasks, log_grad_conflicts=True, seed=seed)
        self.conflict_thresh = float(conflict_thresh)
        self.use_magnitude_preserving = bool(use_magnitude_preserving)
        self.max_scale = float(max_scale)

    def _rectify_and_write_backbone(
        self,
        stage_params: Dict[str, List[nn.Parameter]],
        accum_grads: Dict[str, Dict[str, torch.Tensor]],
        active_tasks: List[str],
    ) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        for st in STAGE_NAMES:
            params_st = stage_params[st]
            if not params_st:
                continue
            per_t = {t: accum_grads[t][st] for t in active_tasks}

            # Non-finite guard: pass raw sum through to GradScaler without projection
            if not all(bool(torch.isfinite(g).all()) for g in per_t.values()):
                stats[f"nonfinite_{st}"] = 1.0
                raw_sum = torch.stack([per_t[t] for t in active_tasks], dim=0).sum(dim=0)
                _scatter_param_grads(params_st, raw_sum)
                continue

            stats.update(_compute_pairwise_stage_stats(per_t, active_tasks, st))

            order = list(active_tasks)
            self._rng.shuffle(order)

            rectified: List[torch.Tensor] = []
            proj_count = 0
            for ti in order:
                gi_orig = per_t[ti]
                orig_norm = float(torch.linalg.vector_norm(gi_orig).item())
                if orig_norm < NORM_EPS:
                    rectified.append(gi_orig)
                    continue

                gi_hat = gi_orig.clone()
                projected = False
                for tj in order:
                    if tj == ti:
                        continue
                    gj = per_t[tj]
                    nj = float(torch.linalg.vector_norm(gj).item())
                    if nj < NORM_EPS:
                        continue
                    ni_hat = float(torch.linalg.vector_norm(gi_hat).item())
                    if ni_hat < NORM_EPS:
                        break
                    dot = torch.dot(gi_hat, gj)
                    cos = float(dot.item()) / (ni_hat * nj + 1e-12)
                    if cos < self.conflict_thresh:
                        gi_hat = gi_hat - (dot / (nj * nj + 1e-12)) * gj
                        projected = True

                if projected:
                    proj_count += 1
                    if self.use_magnitude_preserving:
                        hat_norm = float(torch.linalg.vector_norm(gi_hat).item())
                        if hat_norm >= NORM_EPS:
                            scale = min(self.max_scale, max(1.0, orig_norm / (hat_norm + 1e-12)))
                            gi_hat = gi_hat * scale

                rectified.append(gi_hat)

            stats[f"proj_rate_{st}"] = proj_count / float(len(order))
            final_g = torch.stack(rectified, dim=0).sum(dim=0)
            _scatter_param_grads(params_st, final_g)
        return stats


class PCGradRectifier(BaseGradRectifier):
    """PCGrad baseline (Yu et al., NeurIPS 2020): global flattened projection without scaling."""

    method_name = "pcgrad"

    def __init__(self, tasks: Sequence[str], seed: int = 42) -> None:
        super().__init__(tasks=tasks, log_grad_conflicts=True, seed=seed)

    def _rectify_and_write_backbone(
        self,
        stage_params: Dict[str, List[nn.Parameter]],
        accum_grads: Dict[str, Dict[str, torch.Tensor]],
        active_tasks: List[str],
    ) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        stage_lengths: List[Tuple[str, int]] = []
        for st in STAGE_NAMES:
            per_t = {t: accum_grads[t][st] for t in active_tasks}
            if all(bool(torch.isfinite(g).all()) for g in per_t.values()):
                stats.update(_compute_pairwise_stage_stats(per_t, active_tasks, st))
            stage_lengths.append((st, int(accum_grads[active_tasks[0]][st].numel())))

        global_grads = {
            t: torch.cat([accum_grads[t][st] for st in STAGE_NAMES], dim=0) for t in active_tasks
        }
        if not all(bool(torch.isfinite(g).all()) for g in global_grads.values()):
            stats["nonfinite_global"] = 1.0
            final_global = torch.stack([global_grads[t] for t in active_tasks], dim=0).sum(dim=0)
        else:
            order = list(active_tasks)
            self._rng.shuffle(order)
            rectified: List[torch.Tensor] = []
            for ti in order:
                gi_hat = global_grads[ti].clone()
                if float(torch.linalg.vector_norm(gi_hat).item()) < NORM_EPS:
                    rectified.append(gi_hat)
                    continue
                for tj in order:
                    if tj == ti:
                        continue
                    gj = global_grads[tj]
                    nj = float(torch.linalg.vector_norm(gj).item())
                    if nj < NORM_EPS:
                        continue
                    dot = torch.dot(gi_hat, gj)
                    if float(dot.item()) < 0.0:
                        gi_hat = gi_hat - (dot / (nj * nj + 1e-12)) * gj
                rectified.append(gi_hat)
            final_global = torch.stack(rectified, dim=0).sum(dim=0)

        offset = 0
        for st, length in stage_lengths:
            if length > 0:
                _scatter_param_grads(stage_params[st], final_global[offset : offset + length])
            offset += length
        return stats


class CAGradRectifier(BaseGradRectifier):
    """CAGrad baseline (Liu et al., NeurIPS 2021): conflict-averse global gradient descent."""

    method_name = "cagrad"

    def __init__(self, tasks: Sequence[str], c: float = 0.4, seed: int = 42) -> None:
        super().__init__(tasks=tasks, log_grad_conflicts=True, seed=seed)
        self.c = float(c)

    def _rectify_and_write_backbone(
        self,
        stage_params: Dict[str, List[nn.Parameter]],
        accum_grads: Dict[str, Dict[str, torch.Tensor]],
        active_tasks: List[str],
    ) -> Dict[str, float]:
        stats: Dict[str, float] = {}
        stage_lengths: List[Tuple[str, int]] = []
        for st in STAGE_NAMES:
            per_t = {t: accum_grads[t][st] for t in active_tasks}
            if all(bool(torch.isfinite(g).all()) for g in per_t.values()):
                stats.update(_compute_pairwise_stage_stats(per_t, active_tasks, st))
            stage_lengths.append((st, int(accum_grads[active_tasks[0]][st].numel())))

        global_grads = {
            t: torch.cat([accum_grads[t][st] for st in STAGE_NAMES], dim=0) for t in active_tasks
        }
        if not all(bool(torch.isfinite(g).all()) for g in global_grads.values()):
            stats["nonfinite_global"] = 1.0
            final_global = torch.stack([global_grads[t] for t in active_tasks], dim=0).sum(dim=0)
        else:
            valid_tasks = [
                t for t in active_tasks if float(torch.linalg.vector_norm(global_grads[t]).item()) >= NORM_EPS
            ]
            if len(valid_tasks) < 2:
                final_global = torch.stack([global_grads[t] for t in active_tasks], dim=0).sum(dim=0)
            else:
                g_mat = torch.stack([global_grads[t] for t in valid_tasks], dim=0)  # (K, D)
                # Normalize by max diagonal Gram entry to remain invariant to AMP GradScaler factor S
                gg = torch.matmul(g_mat, g_mat.t()).detach().cpu().numpy().astype(np.float64)
                ref = float(np.max(np.diag(gg)))
                if ref <= 1e-16 or not math.isfinite(ref):
                    final_global = g_mat.sum(dim=0)
                else:
                    w_np = _solve_cagrad_weights(gg / ref, c=self.c)
                    w_t = torch.tensor(w_np, device=g_mat.device, dtype=torch.float32)
                    g0 = g_mat.mean(dim=0)
                    gw = torch.matmul(w_t, g_mat)
                    g0_norm = torch.linalg.vector_norm(g0)
                    gw_norm = torch.linalg.vector_norm(gw)
                    if float(gw_norm.item()) >= NORM_EPS:
                        lam = (self.c * g0_norm) / (gw_norm + 1e-12)
                        d_vec = g0 + lam * gw
                    else:
                        d_vec = g0
                    # Match sum-of-tasks scale convention (multiply mean direction by K)
                    final_global = d_vec * float(len(valid_tasks))

        offset = 0
        for st, length in stage_lengths:
            if length > 0:
                _scatter_param_grads(stage_params[st], final_global[offset : offset + length])
            offset += length
        return stats


def build_grad_rectifier(cfg: Dict[str, Any], tasks: Sequence[str]) -> BaseGradRectifier:
    """Instantiate gradient conflict rectifier from resolved YAML config."""
    opt_cfg = cfg.get("optim", {})
    g_cfg = opt_cfg.get("grad_rectifier", {})
    method = str(g_cfg.get("method", "lcgr")).strip().lower()
    seed = int(cfg.get("train", {}).get("seed", cfg.get("experiment", {}).get("seed", 42)))
    log_conflicts = bool(g_cfg.get("log_grad_conflicts", False))

    if len(tasks) < 2 or method == "none":
        return BaseGradRectifier(tasks=tasks, log_grad_conflicts=log_conflicts, seed=seed)
    if method == "lcgr":
        return LayerwiseGradRectifier(
            tasks=tasks,
            conflict_thresh=float(g_cfg.get("conflict_thresh", 0.0)),
            use_magnitude_preserving=bool(g_cfg.get("use_magnitude_preserving", True)),
            max_scale=float(g_cfg.get("max_scale", 2.0)),
            seed=seed,
        )
    if method == "pcgrad":
        return PCGradRectifier(tasks=tasks, seed=seed)
    if method == "cagrad":
        return CAGradRectifier(tasks=tasks, c=float(g_cfg.get("c", 0.4)), seed=seed)
    raise ValueError(f"Unsupported grad_rectifier method '{method}'. Choose from: none, lcgr, pcgrad, cagrad")
