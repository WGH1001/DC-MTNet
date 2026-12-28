# -*- coding: utf-8 -*-
"""Production AMP Trainer with grad_accum_steps, LCGR/RPW integration, CSV/TB logging, and lossless --resume."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from engine.evaluator import Evaluator
from losses.multitask_loss import MultiTaskLossBundle
from models.backbones.base import STAGE_NAMES
from optim.grad_rectifier import BaseGradRectifier
from optim.task_weighting import BaseTaskWeighter, GradNormWeighter
from utils.config import save_resolved_config
from utils.seed import _to_cpu_byte_tensor, get_rng_state, set_rng_state


def _build_adamw_param_groups(
    model: nn.Module,
    weighter: BaseTaskWeighter,
    lr: float,
    weight_decay: float,
    backbone_lr_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    """Build AdamW parameter groups with no weight decay on 1D norm/bias/log_var parameters."""
    bb_param_ids = set()
    if hasattr(model, "get_backbone_stage_params"):
        for params in model.get_backbone_stage_params(trainable_only=True).values():
            for p in params:
                bb_param_ids.add(id(p))

    bb_decay, bb_no_decay, other_decay, other_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name.lower())
        if id(p) in bb_param_ids:
            (bb_no_decay if is_no_decay else bb_decay).append(p)
        else:
            (other_no_decay if is_no_decay else other_decay).append(p)

    # Include learnable log_vars of UW / UDW (never GradNorm task_weights, updated separately)
    weighter_params: List[nn.Parameter] = []
    if not isinstance(weighter, GradNormWeighter):
        weighter_params = [p for p in weighter.parameters() if p.requires_grad]

    groups: List[Dict[str, Any]] = []
    bb_lr = lr * float(backbone_lr_scale)
    if bb_decay:
        groups.append({"params": bb_decay, "lr": bb_lr, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0})
    if other_decay:
        groups.append({"params": other_decay, "lr": lr, "weight_decay": weight_decay})
    if other_no_decay:
        groups.append({"params": other_no_decay, "lr": lr, "weight_decay": 0.0})
    if weighter_params:
        groups.append({"params": weighter_params, "lr": lr, "weight_decay": 0.0})
    return groups


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 5,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Epoch-level linear warmup followed by cosine decay down to min_lr_ratio."""
    total = max(1, int(total_epochs))
    warmup = max(0, min(int(warmup_epochs), total - 1))

    def _lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        denom = max(1, total - warmup)
        progress = min(1.0, max(0.0, float(epoch - warmup) / float(denom)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _flatten_metrics(prefix: str, d: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten_metrics(f"{prefix}_{k}" if prefix else k, v))
        elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[f"{prefix}_{k}" if prefix else k] = float(v)
    return out


def _append_csv_row(csv_path: Path, row: Dict[str, Any]) -> None:
    """Append a row to CSV while seamlessly extending columns if new keys appear."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: List[Dict[str, Any]] = []
    fieldnames: List[str] = []

    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            existing_rows = list(reader)

    new_keys = [k for k in row.keys() if k not in fieldnames]
    if new_keys or not csv_path.is_file():
        fieldnames.extend(new_keys)
        existing_rows.append(row)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in existing_rows:
                writer.writerow(r)
    else:
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)


class Trainer:
    """End-to-end multi-task trainer supporting AMP, grad accumulation, LCGR/UDW, and lossless resume."""

    def __init__(
        self,
        model: nn.Module,
        loss_bundle: MultiTaskLossBundle,
        weighter: BaseTaskWeighter,
        rectifier: BaseGradRectifier,
        evaluator: Evaluator,
        cfg: Dict[str, Any],
        output_dir: Union[str, Path],
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model = model.to(self.device)
        self.loss_bundle = loss_bundle.to(self.device)
        self.weighter = weighter.to(self.device)
        self.rectifier = rectifier
        self.evaluator = evaluator
        self.tasks: List[str] = list(getattr(model, "tasks", loss_bundle.tasks))

        train_cfg = cfg.get("train", {})
        opt_cfg = cfg.get("optim", {})
        adapter_cfg = cfg.get("model", {}).get("adapter", {})

        self.epochs: int = int(train_cfg.get("epochs", 100))
        self.grad_accum_steps: int = max(1, int(train_cfg.get("grad_accum_steps", 1)))
        self.clip_grad_norm: float = float(train_cfg.get("clip_grad_norm", 5.0))
        self.eval_interval: int = max(1, int(train_cfg.get("eval_interval", 1)))
        self.orth_weight: float = float(adapter_cfg.get("orth_weight", 0.05))

        # AMP setup: init_scale=1024.0 prevents step-1 FP16 overflow when true grad >= 1.0
        amp_cfg_dtype = str(train_cfg.get("amp_dtype", "fp16")).strip().lower()
        self.use_amp: bool = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.amp_dtype: torch.dtype = torch.bfloat16 if amp_cfg_dtype == "bf16" else torch.float16
        scaler_enabled = self.use_amp and (self.amp_dtype == torch.float16)
        self.scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=float(train_cfg.get("amp_init_scale", 1024.0)),
            enabled=scaler_enabled,
        )

        lr = float(opt_cfg.get("lr", 3e-4))
        weight_decay = float(opt_cfg.get("weight_decay", 1e-2))
        backbone_lr_scale = float(opt_cfg.get("backbone_lr_scale", 1.0))
        param_groups = _build_adamw_param_groups(
            self.model,
            self.weighter,
            lr=lr,
            weight_decay=weight_decay,
            backbone_lr_scale=backbone_lr_scale,
        )
        self.optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
        self.scheduler = _build_cosine_warmup_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=int(opt_cfg.get("warmup_epochs", 5)),
            min_lr_ratio=float(opt_cfg.get("min_lr_ratio", 0.01)),
        )

        self.start_epoch: int = 0
        self.global_step: int = 0
        self.best_score: float = -1.0
        self.best_epoch: int = -1

        # Optional TensorBoard writer (gracefully disabled when tensorboard is absent locally)
        self.tb_writer: Any = None
        if bool(train_cfg.get("use_tensorboard", True)):
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))
            except ImportError:
                self.tb_writer = None

    def _move_batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {
            "images": batch["images"].to(self.device, non_blocking=True),
            "cls_targets": batch["cls_targets"].to(self.device, non_blocking=True),
            "seg_masks": (
                batch["seg_masks"].to(self.device, non_blocking=True)
                if batch.get("seg_masks") is not None
                else None
            ),
            "det_boxes": [b.to(self.device, non_blocking=True) for b in batch["det_boxes"]],
            "det_labels": [l.to(self.device, non_blocking=True) for l in batch["det_labels"]],
            "meta": batch.get("meta", []),
        }
        return moved

    def save_checkpoint(
        self,
        path: Union[str, Path],
        epoch: int,
        train_loader: Optional[DataLoader] = None,
    ) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        dl_gen = getattr(train_loader, "generator", None) if train_loader is not None else None
        payload = {
            "epoch": int(epoch),
            "global_step": int(self.global_step),
            "best_score": float(self.best_score),
            "best_epoch": int(self.best_epoch),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "weighter_state_dict": self.weighter.state_dict(),
            "rectifier_state_dict": self.rectifier.state_dict(),
            "rng_state": get_rng_state(),
            "dataloader_generator_state": dl_gen.get_state() if dl_gen is not None else None,
            "config": self.cfg,
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def resume(
        self,
        checkpoint_path: Union[str, Path],
        train_loader: Optional[DataLoader] = None,
    ) -> int:
        """Restore complete training state (model, optimizer, scheduler, scaler, weighter, RNG, DataLoader shuffle)."""
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "weighter_state_dict" in ckpt and ckpt["weighter_state_dict"] is not None:
            self.weighter.load_state_dict(ckpt["weighter_state_dict"])
        if "rectifier_state_dict" in ckpt and ckpt["rectifier_state_dict"] is not None:
            self.rectifier.load_state_dict(ckpt["rectifier_state_dict"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_score = float(ckpt.get("best_score", -1.0))
        self.best_epoch = int(ckpt.get("best_epoch", -1))
        self.start_epoch = int(ckpt["epoch"]) + 1
        if "rng_state" in ckpt and ckpt["rng_state"] is not None:
            set_rng_state(ckpt["rng_state"])
        dl_gen_state = ckpt.get("dataloader_generator_state")
        dl_gen = getattr(train_loader, "generator", None) if train_loader is not None else None
        if dl_gen is not None and dl_gen_state is not None:
            dl_gen.set_state(_to_cpu_byte_tensor(dl_gen_state))
        return self.start_epoch

    def train_one_epoch(self, train_loader: DataLoader, epoch: int) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Run one training epoch with exact grad_accum_steps boundaries and LCGR/UDW logging."""
        self.model.train()
        self.rectifier.reset_accumulation()

        num_batches = len(train_loader)
        loss_sums: Dict[str, float] = {}
        loss_counts: Dict[str, int] = {}
        raw_task_sums: Dict[str, float] = {t: 0.0 for t in self.tasks}
        raw_task_counts: Dict[str, int] = {t: 0 for t in self.tasks}
        grad_stat_sums: Dict[str, float] = {}
        grad_stat_counts: Dict[str, int] = {}

        all_opt_params = [p for g in self.optimizer.param_groups for p in g["params"] if p.requires_grad]

        win_raw_sums: Dict[str, float] = {t: 0.0 for t in self.tasks}
        win_raw_counts: Dict[str, int] = {t: 0 for t in self.tasks}
        win_det_pos: float = 0.0
        win_has_det_pos_key: bool = False

        self.optimizer.zero_grad(set_to_none=True)
        for batch_idx, raw_batch in enumerate(train_loader):
            batch = self._move_batch_to_device(raw_batch)
            window_idx = batch_idx % self.grad_accum_steps
            is_last_batch = batch_idx == (num_batches - 1)
            is_step_boundary = (window_idx == self.grad_accum_steps - 1) or is_last_batch

            # Exact divisor for the current accumulation window (handles partial tail window cleanly)
            window_start = batch_idx - window_idx
            window_size = min(self.grad_accum_steps, num_batches - window_start)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(batch["images"], return_diagnostics=False)
                raw_losses, loss_logs = self.loss_bundle(outputs, batch, self.model)

            # Accumulate current grad-accumulation window raw losses & positive detection counts for RPW
            for t in self.tasks:
                if t in raw_losses:
                    v_raw = float(raw_losses[t].detach().item())
                    if math.isfinite(v_raw):
                        win_raw_sums[t] += v_raw
                        win_raw_counts[t] += 1
            if "det_num_pos" in loss_logs and math.isfinite(float(loss_logs["det_num_pos"])):
                win_det_pos += float(loss_logs["det_num_pos"])
                win_has_det_pos_key = True

            # GradNorm baseline updates task weights wrt shared Stage 4 before main backward
            if isinstance(self.weighter, GradNormWeighter) and is_step_boundary:
                stage_params = self.model.get_backbone_stage_params(trainable_only=True)
                has_det_pos = ("det" not in self.tasks) or (float(loss_logs.get("det_num_pos", 0.0)) > 0.0)
                self.weighter.update_weights(
                    raw_losses,
                    stage_params.get(STAGE_NAMES[-1], []),
                    scaler=self.scaler,
                    has_det_pos=has_det_pos,
                )

            weighted_losses, weight_logs = self.weighter.compute_weighted_losses(raw_losses)
            l_orth = outputs.get("l_orth")

            grad_stats = self.rectifier.backward_and_rectify(
                model=self.model,
                weighted_losses=weighted_losses,
                l_orth=l_orth,
                orth_weight=self.orth_weight,
                scaler=self.scaler,
                accum_divisor=window_size,
                is_step_boundary=is_step_boundary,
            )

            if is_step_boundary:
                prev_scale = float(self.scaler.get_scale()) if self.scaler.is_enabled() else 1.0
                self.scaler.unscale_(self.optimizer)
                if self.clip_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(all_opt_params, max_norm=self.clip_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                new_scale = float(self.scaler.get_scale()) if self.scaler.is_enabled() else 1.0
                step_not_skipped = (not self.scaler.is_enabled()) or (new_scale >= prev_scale)

                if step_not_skipped:
                    win_raw_losses = {
                        t: torch.tensor(win_raw_sums[t] / float(win_raw_counts[t]), dtype=torch.float32)
                        for t in self.tasks
                        if win_raw_counts[t] > 0
                    }
                    win_logs: Optional[Dict[str, float]] = (
                        {"det_num_pos": win_det_pos} if win_has_det_pos_key else None
                    )
                    self.weighter.observe_step(win_raw_losses, win_logs)

                win_raw_sums = {t: 0.0 for t in self.tasks}
                win_raw_counts = {t: 0 for t in self.tasks}
                win_det_pos = 0.0
                win_has_det_pos_key = False

                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            # Accumulate clean scalar logs
            for k, v in {**loss_logs, **weight_logs}.items():
                if math.isfinite(float(v)):
                    loss_sums[k] = loss_sums.get(k, 0.0) + float(v)
                    loss_counts[k] = loss_counts.get(k, 0) + 1

            for t in self.tasks:
                if t in raw_losses:
                    val = float(raw_losses[t].detach().item())
                    if math.isfinite(val):
                        raw_task_sums[t] += val
                        raw_task_counts[t] += 1

            for k, v in grad_stats.items():
                if math.isfinite(float(v)):
                    grad_stat_sums[k] = grad_stat_sums.get(k, 0.0) + float(v)
                    grad_stat_counts[k] = grad_stat_counts.get(k, 0) + 1

        train_logs = {k: loss_sums[k] / max(loss_counts[k], 1) for k in sorted(loss_sums)}
        raw_means = {
            t: raw_task_sums[t] / max(raw_task_counts[t], 1) for t in self.tasks if raw_task_counts[t] > 0
        }
        self.weighter.on_epoch_end(raw_means)

        grad_epoch_logs = {k: grad_stat_sums[k] / max(grad_stat_counts[k], 1) for k in sorted(grad_stat_sums)}
        return train_logs, grad_epoch_logs

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        resume_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Run full training loop, periodic evaluation, best/last checkpointing, and optional test."""
        save_resolved_config(self.cfg, self.output_dir / "config_resolved.yaml")

        if resume_path is not None:
            self.resume(resume_path, train_loader=train_loader)

        metrics_csv = self.output_dir / "metrics_epoch.csv"
        grad_csv = self.output_dir / "grad_conflicts.csv"
        last_val_metrics: Dict[str, Any] = {}

        for epoch in range(self.start_epoch, self.epochs):
            t0 = time.perf_counter()
            current_lr = float(self.optimizer.param_groups[0]["lr"])
            train_logs, grad_logs = self.train_one_epoch(train_loader, epoch)
            self.scheduler.step()
            elapsed = time.perf_counter() - t0

            row: Dict[str, Any] = {
                "epoch": epoch + 1,
                "lr": current_lr,
                "epoch_sec": elapsed,
                "amp_scale": float(self.scaler.get_scale()) if self.scaler.is_enabled() else 1.0,
            }
            for k, v in train_logs.items():
                row[f"train_{k}"] = v

            should_eval = val_loader is not None and (
                ((epoch + 1) % self.eval_interval == 0) or (epoch + 1 == self.epochs)
            )
            if should_eval and val_loader is not None:
                last_val_metrics = self.evaluator.evaluate(
                    self.model,
                    val_loader,
                    device=self.device,
                    use_amp=self.use_amp,
                    amp_dtype=self.amp_dtype,
                )
                flat_val = _flatten_metrics("val", last_val_metrics)
                row.update(flat_val)

                comp_score = float(last_val_metrics["composite_score"])
                if comp_score > self.best_score:
                    self.best_score = comp_score
                    self.best_epoch = epoch + 1
                    self.save_checkpoint(self.output_dir / "best.pth", epoch=epoch, train_loader=train_loader)

            self.save_checkpoint(self.output_dir / "last.pth", epoch=epoch, train_loader=train_loader)
            _append_csv_row(metrics_csv, row)

            if grad_logs:
                grad_row = {"epoch": epoch + 1, **grad_logs}
                _append_csv_row(grad_csv, grad_row)

            if self.tb_writer is not None:
                for k, v in row.items():
                    if k != "epoch" and isinstance(v, (int, float)):
                        self.tb_writer.add_scalar(k, float(v), epoch + 1)
                for k, v in grad_logs.items():
                    self.tb_writer.add_scalar(f"grad/{k}", float(v), epoch + 1)

        test_metrics: Optional[Dict[str, Any]] = None
        if test_loader is not None:
            best_ckpt = self.output_dir / "best.pth"
            if best_ckpt.is_file():
                ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
                self.model.load_state_dict(ckpt["model_state_dict"])
            test_metrics = self.evaluator.evaluate(
                self.model,
                test_loader,
                device=self.device,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                collect_per_sample=True,
                keep_vis_arrays=False,
            )
            per_sample = test_metrics.pop("per_sample", None)
            if per_sample is not None:
                with (self.output_dir / "per_sample_eval.json").open("w", encoding="utf-8") as f:
                    json.dump(per_sample, f, indent=2, ensure_ascii=False)

        det_backend = (
            (test_metrics or {}).get("det_eval_backend")
            if test_metrics is not None
            else last_val_metrics.get("det_eval_backend")
        )
        summary = {
            "experiment_name": self.cfg.get("experiment", {}).get("name", self.output_dir.name),
            "dataset": self.cfg.get("data", {}).get("name", "unknown"),
            "model_name": self.cfg.get("model", {}).get("name", "dc_mtnet"),
            "backbone": self.cfg.get("model", {}).get("backbone", "convnext_tiny"),
            "adapter_type": self.cfg.get("model", {}).get("adapter", {}).get("type", "foda"),
            "weighting_method": self.cfg.get("optim", {}).get("weighting", {}).get("method", "rpw"),
            "rectifier_method": self.cfg.get("optim", {}).get("grad_rectifier", {}).get("method", "lcgr"),
            "seed": int(
                self.cfg.get("train", {}).get("seed", self.cfg.get("experiment", {}).get("seed", 42))
            ),
            "best_epoch": self.best_epoch,
            "best_composite_score": self.best_score,
            "det_eval_backend": det_backend,
            "last_val_metrics": last_val_metrics,
            "test_metrics": test_metrics,
            "tasks": self.tasks,
            "output_dir": str(self.output_dir),
        }
        with (self.output_dir / "test_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        if self.tb_writer is not None:
            self.tb_writer.close()

        return summary
