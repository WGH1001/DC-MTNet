# -*- coding: utf-8 -*-
"""Phase 3 unit tests: losses, all-negative safety, UDW formula, LCGR/grad_accum, baselines, metrics, Trainer/resume, Diagnostics."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.datasets import SyntheticMultiTaskDataset, multitask_collate_fn
from engine.diagnostics import DiagnosticsEngine, compute_linear_cka
from engine.evaluator import Evaluator, build_evaluator
from engine.trainer import Trainer
from losses.cls_loss import ClassificationLoss
from losses.det_loss import FCOSDetectionLoss
from losses.multitask_loss import MultiTaskLossBundle, build_loss_bundle
from losses.seg_loss import SegmentationLoss
from metrics.cls_metrics import ClassificationMeter
from metrics.det_metrics import DetectionMeter
from metrics.mtl_summary import (
    compute_composite_score,
    compute_delta_m,
    paired_significance_test,
    summarize_multiseed,
)
from metrics.seg_metrics import SegmentationMeter
from models.backbones.base import STAGE_NAMES
from models.baselines.mtl_architectures import build_mtl_model
from models.heads.fcos_head import FCOSLiteHead
from models.mtl_net import DCMTNet
from optim.grad_rectifier import (
    BaseGradRectifier,
    CAGradRectifier,
    LayerwiseGradRectifier,
    PCGradRectifier,
    build_grad_rectifier,
)
from optim.task_weighting import (
    DynamicWeightAverage,
    EqualWeighter,
    GradNormWeighter,
    UncertaintyDifficultyWeighter,
    UncertaintyWeighter,
    build_task_weighter,
)
from utils.profiler import profile_model_efficiency
from utils.seed import seed_everything


def _make_dry_run_cfg(
    model_name: str = "dc_mtnet",
    backbone: str = "mobilenet_v3_large",
    adapter_type: str = "foda",
    weighting: str = "udw",
    rectifier: str = "lcgr",
    epochs: int = 2,
    grad_accum_steps: int = 2,
    amp: bool = True,
) -> dict:
    return {
        "experiment": {"name": "phase3_dry_run", "seed": 42},
        "data": {
            "dataset_name": "synthetic",
            "cls_mode": "multilabel",
            "has_mask": True,
            "num_cls_classes": 3,
            "num_seg_classes": 4,
            "num_det_classes": 3,
            "input_size": [128, 128],
        },
        "model": {
            "name": model_name,
            "backbone": backbone,
            "pretrained": False,
            "tasks": ["cls", "seg", "det"],
            "adapter": {
                "type": adapter_type,
                "rank": 16,
                "use_haar": True,
                "use_strip": True,
                "use_gcti": True,
                "orth_weight": 0.05,
            },
            "heads": {
                "cls": {"hidden_dim": 64, "dropout": 0.1},
                "seg": {"fpn_dim": 64},
                "det": {"fpn_dim": 64, "use_mask_guided_assign": False},
            },
        },
        "loss": {},
        "optim": {
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "warmup_epochs": 1,
            "weighting": {"method": weighting},
            "grad_rectifier": {"method": rectifier, "conflict_thresh": 0.0, "max_scale": 2.0},
        },
        "train": {
            "epochs": epochs,
            "grad_accum_steps": grad_accum_steps,
            "amp": amp,
            "amp_dtype": "fp16",
            "amp_init_scale": 1024.0,
            "clip_grad_norm": 5.0,
            "use_tensorboard": False,
        },
        "eval": {"det_conf_thresh": 0.05, "det_nms_iou": 0.50, "det_max_det": 50},
    }


class TestLossesAndAllNegativeSafety(unittest.TestCase):
    def test_all_negative_batch_binary_and_multiclass_zero_nan(self) -> None:
        torch.manual_seed(0)
        # 1) KolektorSDD2-like binary mode: all normal images (zero masks, zero boxes)
        cls_bin = ClassificationLoss(cls_mode="binary", pos_weight=5.0)
        seg_bin = SegmentationLoss(num_classes=1)
        det_fn = FCOSDetectionLoss()

        cls_logits = torch.randn(2, 1, requires_grad=True)
        cls_t = torch.zeros(2, 1)
        l_cls, _ = cls_bin(cls_logits, cls_t)
        self.assertTrue(torch.isfinite(l_cls))
        l_cls.backward()
        self.assertTrue(torch.isfinite(cls_logits.grad).all())

        seg_logits = torch.randn(2, 1, 64, 64, requires_grad=True)
        seg_t = torch.zeros(2, 64, 64, dtype=torch.long)
        l_seg, seg_sub = seg_bin(seg_logits, seg_t)
        self.assertTrue(torch.isfinite(l_seg))
        self.assertGreaterEqual(seg_sub["seg_dice"], 0.0)
        self.assertLessEqual(seg_sub["seg_dice"], 1.0)
        l_seg.backward()
        self.assertTrue(torch.isfinite(seg_logits.grad).all())

        # 2) Severstal-like multiclass mode: all-negative batch AND partial-class batch
        seg_mc = SegmentationLoss(num_classes=5)
        mc_logits = torch.randn(2, 5, 64, 64, requires_grad=True)
        mc_empty = torch.zeros(2, 64, 64, dtype=torch.long)
        l_seg_empty, sub_empty = seg_mc(mc_logits, mc_empty)
        self.assertTrue(torch.isfinite(l_seg_empty))
        self.assertGreaterEqual(sub_empty["seg_dice"], 0.0)
        self.assertLessEqual(sub_empty["seg_dice"], 1.0)
        l_seg_empty.backward()
        self.assertTrue(torch.isfinite(mc_logits.grad).all())

        # Partial foreground (only class 2 present, classes 1,3,4 absent)
        mc_logits2 = torch.randn(2, 5, 64, 64, requires_grad=True)
        mc_partial = torch.zeros(2, 64, 64, dtype=torch.long)
        mc_partial[0, 10:20, 10:20] = 2
        l_seg_part, _ = seg_mc(mc_logits2, mc_partial)
        self.assertTrue(torch.isfinite(l_seg_part))
        l_seg_part.backward()
        self.assertTrue(torch.isfinite(mc_logits2.grad).all())

        # 3) FCOS det loss on all-negative batch (N_pos == 0)
        fcos = FCOSLiteHead(in_channels=[24, 40, 112, 960], num_classes=3, fpn_dim=32)
        feats = [
            torch.randn(2, 24, 32, 32, requires_grad=True),
            torch.randn(2, 40, 16, 16, requires_grad=True),
            torch.randn(2, 112, 8, 8, requires_grad=True),
            torch.randn(2, 960, 4, 4, requires_grad=True),
        ]
        det_out = fcos(feats)
        empty_boxes = [torch.zeros((0, 4), dtype=torch.float32) for _ in range(2)]
        empty_labels = [torch.zeros((0,), dtype=torch.long) for _ in range(2)]
        l_det, det_sub = det_fn(det_out, fcos, empty_boxes, empty_labels, gt_masks=None)

        self.assertEqual(det_sub["det_num_pos"], 0.0)
        self.assertEqual(det_sub["det_reg"], 0.0)
        self.assertEqual(det_sub["det_ctr"], 0.0)
        self.assertTrue(torch.isfinite(l_det))
        l_det.backward()
        for name, p in fcos.named_parameters():
            self.assertIsNotNone(p.grad, f"Param '{name}' disconnected from graph on N_pos==0 batch")
            self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in '{name}' on N_pos==0 batch")

        # 4) FCOS det loss with positive boxes (CIoU + Center-ness active)
        fcos.zero_grad(set_to_none=True)
        det_out2 = fcos([f.detach().requires_grad_(True) for f in feats])
        pos_boxes = [torch.tensor([[16.0, 16.0, 48.0, 52.0]], dtype=torch.float32), torch.zeros((0, 4))]
        pos_labels = [torch.tensor([1], dtype=torch.long), torch.zeros((0,), dtype=torch.long)]
        l_det2, det_sub2 = det_fn(det_out2, fcos, pos_boxes, pos_labels)
        self.assertGreater(det_sub2["det_num_pos"], 0.0)
        self.assertGreater(det_sub2["det_reg"], 0.0)
        self.assertGreater(det_sub2["det_ctr"], 0.0)
        self.assertTrue(torch.isfinite(l_det2))
        l_det2.backward()
        for p in fcos.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())


class TestUDWAndGradRectifiers(unittest.TestCase):
    def test_udw_corrected_formula_decouples_beta_from_s(self) -> None:
        udw = UncertaintyDifficultyWeighter(tasks=["cls", "seg", "det"], temperature=2.0, ema_alpha=1.0)
        # Warmup epochs 1..2 keep beta == 1.0
        self.assertTrue(torch.allclose(udw.betas, torch.ones(3)))
        udw.on_epoch_end({"cls": 1.0, "seg": 1.0, "det": 1.0})
        self.assertTrue(torch.allclose(udw.betas, torch.ones(3)))

        # Epoch 2: cls drops fast (0.2), det moderate (0.7), seg slow/hard (0.95)
        udw.on_epoch_end({"cls": 0.2, "seg": 0.95, "det": 0.7})
        betas = udw.betas.tolist()
        self.assertAlmostEqual(sum(betas), 3.0, places=5)
        self.assertGreater(betas[1], betas[2])  # seg > det
        self.assertGreater(betas[2], betas[0])  # det > cls

        # Mathematical stationary-point proof:
        # At s_t = log(L_t), d/ds_t [beta_t * (0.5 * exp(-s_t) * L_t + 0.5 * s_t)] == 0.0
        # regardless of beta_t != 1.0 (proving s_t does NOT absorb/cancel beta_t).
        raw = {
            "cls": torch.tensor(2.5),
            "seg": torch.tensor(0.4),
            "det": torch.tensor(1.3),
        }
        with torch.no_grad():
            for t, l_val in raw.items():
                udw.log_vars[t].copy_(torch.log(l_val))

        udw.zero_grad(set_to_none=True)
        weighted, logs = udw.compute_weighted_losses(raw)
        sum(weighted.values()).backward()
        for t in ("cls", "seg", "det"):
            grad_val = abs(float(udw.log_vars[t].grad.item()))
            self.assertLess(grad_val, 1e-6, f"UDW stationary point violated for '{t}': grad={grad_val}")
            self.assertIn(f"beta_{t}", logs)
            self.assertIn(f"w_{t}", logs)

        # Verify state_dict round-trip preserves loss_history and betas
        state = udw.state_dict()
        udw2 = UncertaintyDifficultyWeighter(tasks=["cls", "seg", "det"])
        udw2.load_state_dict(state)
        self.assertTrue(torch.allclose(udw.betas, udw2.betas))
        self.assertEqual(udw.loss_history, udw2.loss_history)

    def test_all_weighting_baselines_and_gradnorm_preserves_graph(self) -> None:
        tasks = ["cls", "seg", "det"]
        for m_name in ("equal", "uw", "dwa", "udw", "gradnorm"):
            w = build_task_weighter({"optim": {"weighting": {"method": m_name}}}, tasks)
            raw = {t: torch.tensor(1.0 + i * 0.3, requires_grad=True) for i, t in enumerate(tasks)}
            weighted, logs = w.compute_weighted_losses(raw)
            self.assertEqual(set(weighted.keys()), set(tasks))
            self.assertGreater(len(logs), 0)
            w.on_epoch_end({t: 1.0 for t in tasks})
            w.on_epoch_end({t: 0.6 for t in tasks})

        # GradNorm update_weights uses linearity identity and preserves main autograd graph
        model = DCMTNet(
            backbone_name="mobilenet_v3_large", pretrained=False, tasks=["cls", "seg"], adapter_rank=8
        )
        gn = GradNormWeighter(tasks=["cls", "seg"])
        x = torch.randn(1, 3, 128, 128)
        out = model(x)
        raw_l = {"cls": out["cls"].pow(2).mean(), "seg": out["seg"].pow(2).mean()}
        gn.compute_weighted_losses(raw_l)  # initializes init_losses
        stage4_params = model.get_backbone_stage_params()["stage4"]
        gn.update_weights(raw_l, stage4_params)
        weighted, _ = gn.compute_weighted_losses(raw_l)
        # Main backward must succeed cleanly without graph-freed error
        (weighted["cls"] + weighted["seg"]).backward()
        self.assertAlmostEqual(float(gn.task_weights.sum().item()), 2.0, places=4)

    def test_lcgr_vs_pcgrad_magnitude_preserving_near_zero_and_nonfinite_guard(self) -> None:
        # 1) Opposing gradients: LCGR restores magnitude while removing conflict; PCGrad shrinks norm
        p = torch.nn.Parameter(torch.zeros(2))
        stage_params = {"stage1": [p], "stage2": [], "stage3": [], "stage4": []}
        # Angle ~ 127 deg (cos = -0.6)
        g_a = torch.tensor([1.0, 0.0])
        g_b = torch.tensor([-0.6, 0.8])
        accum = {
            "cls": {"stage1": g_a.clone(), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
            "seg": {"stage1": g_b.clone(), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
        }

        lcgr = LayerwiseGradRectifier(tasks=["cls", "seg"], conflict_thresh=0.0, use_magnitude_preserving=True)
        stats_l = lcgr._rectify_and_write_backbone(stage_params, accum, ["cls", "seg"])
        self.assertAlmostEqual(stats_l["cos_stage1_cls_seg"], -0.6, places=4)
        self.assertEqual(stats_l["conflict_stage1_cls_seg"], 1.0)
        lcgr_norm = float(torch.linalg.vector_norm(p.grad).item())

        pcgrad = PCGradRectifier(tasks=["cls", "seg"])
        pcgrad._rectify_and_write_backbone(stage_params, accum, ["cls", "seg"])
        pcgrad_norm = float(torch.linalg.vector_norm(p.grad).item())
        self.assertGreater(lcgr_norm, pcgrad_norm)

        cagrad = CAGradRectifier(tasks=["cls", "seg"], c=0.4)
        cagrad._rectify_and_write_backbone(stage_params, accum, ["cls", "seg"])
        self.assertTrue(torch.isfinite(p.grad).all())

        # 2) Near-zero norm (< 1e-8) skips projection cleanly without NaN
        accum_zero = {
            "cls": {"stage1": torch.tensor([1e-12, 0.0]), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
            "seg": {"stage1": torch.tensor([-1.0, 0.0]), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
        }
        for rect in (lcgr, pcgrad, cagrad):
            rect._rectify_and_write_backbone(stage_params, accum_zero, ["cls", "seg"])
            self.assertTrue(torch.isfinite(p.grad).all())

        # 3) Non-finite (Inf) gradient bypasses projection & causes GradScaler backoff
        accum_inf = {
            "cls": {"stage1": torch.tensor([float("inf"), 1.0]), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
            "seg": {"stage1": torch.tensor([1.0, -1.0]), "stage2": torch.zeros(0), "stage3": torch.zeros(0), "stage4": torch.zeros(0)},
        }
        for rect in (lcgr, pcgrad, cagrad):
            st_inf = rect._rectify_and_write_backbone(stage_params, accum_inf, ["cls", "seg"])
            self.assertFalse(bool(torch.isfinite(p.grad).all()))
            self.assertTrue(any("nonfinite" in k for k in st_inf))

        if torch.cuda.is_available():
            p_cu = torch.nn.Parameter(torch.ones(2, device="cuda"))
            opt = torch.optim.SGD([p_cu], lr=0.1)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
            scaler.scale(p_cu.sum()).backward()
            p_cu.grad = torch.tensor([float("inf"), 1.0], device="cuda")
            scaler.unscale_(opt)
            scaler.step(opt)
            scaler.update()
            self.assertEqual(scaler.get_scale(), 512.0)
            self.assertTrue(torch.equal(p_cu.detach(), torch.ones(2, device="cuda")))

    def test_lcgr_grad_accum_steps_2_matches_full_batch_exactly(self) -> None:
        seed_everything(123)
        model_a = DCMTNet(
            backbone_name="mobilenet_v3_large",
            pretrained=False,
            tasks=["cls", "seg", "det"],
            adapter_rank=8,
            cls_hidden_dim=32,
            seg_fpn_dim=32,
            det_fpn_dim=32,
        )
        model_b = DCMTNet(
            backbone_name="mobilenet_v3_large",
            pretrained=False,
            tasks=["cls", "seg", "det"],
            adapter_rank=8,
            cls_hidden_dim=32,
            seg_fpn_dim=32,
            det_fpn_dim=32,
        )
        model_b.load_state_dict(model_a.state_dict())
        # Use eval() to freeze BatchNorm stats so batch=2 vs 2x batch=1 are mathematically identical
        model_a.eval()
        model_b.eval()

        ds = SyntheticMultiTaskDataset(num_samples=2, input_size=(128, 128), seed=99)
        full_batch = multitask_collate_fn([ds[0], ds[1]])
        micro_0 = multitask_collate_fn([ds[0]])
        micro_1 = multitask_collate_fn([ds[1]])

        loss_fn = MultiTaskLossBundle(tasks=["cls", "seg", "det"], cls_mode="multilabel", num_seg_classes=4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        # Reference: 1 full batch of size 2
        rect_a = LayerwiseGradRectifier(tasks=["cls", "seg", "det"], seed=7)
        out_a = model_a(full_batch["images"])
        # Use linear per-sample-additive surrogate losses to isolate exact accumulation math
        raw_a = {
            "cls": out_a["cls"].mean(),
            "seg": out_a["seg"].mean(),
            "det": sum(t.mean() for t in out_a["det"]["cls_logits"]),
        }
        stats_a = rect_a.backward_and_rectify(
            model_a, raw_a, out_a["l_orth"], orth_weight=0.05, scaler=scaler, accum_divisor=1, is_step_boundary=True
        )

        # Target: 2 micro-batches of size 1 with grad_accum_steps=2
        rect_b = LayerwiseGradRectifier(tasks=["cls", "seg", "det"], seed=7)
        out_b0 = model_b(micro_0["images"])
        raw_b0 = {
            "cls": out_b0["cls"].mean(),
            "seg": out_b0["seg"].mean(),
            "det": sum(t.mean() for t in out_b0["det"]["cls_logits"]),
        }
        stats_mid = rect_b.backward_and_rectify(
            model_b, raw_b0, out_b0["l_orth"], orth_weight=0.05, scaler=scaler, accum_divisor=2, is_step_boundary=False
        )
        # Before boundary: no rectification yet, shared backbone .grad remains None
        self.assertEqual(stats_mid, {})
        for p in model_b.backbone.parameters():
            self.assertIsNone(p.grad)

        out_b1 = model_b(micro_1["images"])
        raw_b1 = {
            "cls": out_b1["cls"].mean(),
            "seg": out_b1["seg"].mean(),
            "det": sum(t.mean() for t in out_b1["det"]["cls_logits"]),
        }
        stats_b = rect_b.backward_and_rectify(
            model_b, raw_b1, out_b1["l_orth"], orth_weight=0.05, scaler=scaler, accum_divisor=2, is_step_boundary=True
        )

        # Exact Stage 1-4 cosine & gradient match across full batch vs accum=2
        self.assertEqual(set(stats_a.keys()), set(stats_b.keys()))
        for k in stats_a:
            self.assertAlmostEqual(stats_a[k], stats_b[k], places=4, msg=f"Stat mismatch on '{k}'")

        for (na, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
            if pa.grad is None:
                self.assertIsNone(pb.grad)
            else:
                self.assertIsNotNone(pb.grad, f"Missing grad on {na}")
                norm_a = float(torch.linalg.vector_norm(pa.grad).item())
                diff_l2 = float(torch.linalg.vector_norm(pa.grad - pb.grad).item())
                # With Phase 5 init_scale=0.05 on untrained eval-mode MobileNetV3 (Stage 4 ~1e-8),
                # FP32 GroupNorm kernel ordering yields ~1.5e-3 rel / ~5e-7 abs diff (FP64 verified at 1.2e-13).
                bound = 2e-3 * norm_a + 1e-5
                self.assertLessEqual(
                    diff_l2,
                    bound,
                    f"Grad L2 mismatch on '{na}': diff_l2={diff_l2:.3e} > bound={bound:.3e} (norm={norm_a:.3e})",
                )


class TestArchitectureAndAttentionBaselines(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_all_mtl_architectures_and_attention_replacements_amp_dry_run(self) -> None:
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        ds = SyntheticMultiTaskDataset(num_samples=2, input_size=(128, 128), seed=42)
        batch = multitask_collate_fn([ds[0], ds[1]])

        # All 6 architecture baselines + 5 attention replacements (lightweight backbone for 4GB VRAM safety)
        variants = [
            ("dc_mtnet", "foda"),
            ("hard_sharing", "none"),
            ("residual_adapters", "residual"),
            ("mtan", "none"),
            ("cross_stitch", "none"),
            ("polyhistor", "none"),
            ("dc_mtnet", "se"),
            ("dc_mtnet", "eca"),
            ("dc_mtnet", "cbam"),
            ("dc_mtnet", "ca"),
            ("dc_mtnet", "simam"),
        ]

        for model_name, adapter_type in variants:
            cfg = _make_dry_run_cfg(
                model_name=model_name,
                backbone="mobilenet_v3_large",
                adapter_type=adapter_type,
                amp=use_cuda,
            )
            model = build_mtl_model(cfg).to(device)
            model.train()

            # Verify disjoint stage parameter groups
            stage_groups = model.get_backbone_stage_params(trainable_only=True)
            self.assertEqual(tuple(stage_groups.keys()), STAGE_NAMES)
            ids = [id(p) for st in STAGE_NAMES for p in stage_groups[st]]
            self.assertEqual(len(ids), len(set(ids)), f"Stage overlap in {model_name}/{adapter_type}")
            self.assertGreater(len(ids), 0)

            loss_bundle = build_loss_bundle(cfg, model.tasks).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_cuda)

            images = batch["images"].to(device)
            batch_dev = {
                "images": images,
                "cls_targets": batch["cls_targets"].to(device),
                "seg_masks": batch["seg_masks"].to(device),
                "det_boxes": [b.to(device) for b in batch["det_boxes"]],
                "det_labels": [l.to(device) for l in batch["det_labels"]],
                "meta": batch["meta"],
            }

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                outputs = model(images, return_diagnostics=True)
                raw_losses, _ = loss_bundle(outputs, batch_dev, model)
                total_loss = sum(raw_losses.values()) + 0.05 * outputs["l_orth"]

            self.assertTrue(torch.isfinite(total_loss), f"Non-finite loss in {model_name}/{adapter_type}")
            scaler.scale(total_loss).backward()
            scaler.unscale_(opt)
            for p in model.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad in {model_name}/{adapter_type}")
            scaler.step(opt)
            scaler.update()

            del model, opt, scaler
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()


class TestMetricsStatsAndProfiler(unittest.TestCase):
    def test_cls_seg_det_meters_delta_m_and_stats(self) -> None:
        # Cls perfect binary & multilabel
        cls_m = ClassificationMeter(cls_mode="multilabel", num_classes=3)
        targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        logits = torch.where(targets > 0.5, torch.tensor(6.0), torch.tensor(-6.0))
        cls_m.update(logits, targets)
        cls_res = cls_m.compute()
        self.assertAlmostEqual(cls_res["acc"], 1.0, places=5)
        self.assertAlmostEqual(cls_res["macro_f1"], 1.0, places=5)
        self.assertAlmostEqual(cls_res["roc_auc"], 1.0, places=5)

        # Seg perfect multiclass
        seg_m = SegmentationMeter(num_classes=4)
        gt_mask = torch.zeros((2, 32, 32), dtype=torch.long)
        gt_mask[0, 4:12, 4:12] = 1
        gt_mask[0, 16:24, 16:24] = 2
        gt_mask[1, 8:20, 8:20] = 3
        seg_logits = torch.full((2, 4, 32, 32), -5.0)
        for c in range(4):
            seg_logits[:, c][gt_mask == c] = 5.0
        seg_m.update(seg_logits, gt_mask)
        seg_res = seg_m.compute()
        self.assertAlmostEqual(seg_res["mIoU"], 1.0, places=5)
        self.assertAlmostEqual(seg_res["fg_mIoU"], 1.0, places=5)
        self.assertAlmostEqual(seg_res["macro_dice"], 1.0, places=5)

        # Det perfect & empty
        det_m = DetectionMeter(num_classes=3)
        gt_b = [torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 20.0, 90.0, 80.0]])]
        gt_l = [torch.tensor([0, 2], dtype=torch.long)]
        pred = [{"boxes": gt_b[0].clone(), "scores": torch.tensor([0.95, 0.90]), "labels": gt_l[0].clone()}]
        det_m.update(pred, gt_b, gt_l, [(128, 128)])
        det_res = det_m.compute()
        self.assertGreater(det_res["mAP50"], 0.99)
        self.assertGreater(det_res["mAP50_95"], 0.99)

        det_empty = DetectionMeter(num_classes=3)
        det_empty.update(
            [{"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)}],
            [torch.zeros((0, 4))],
            [torch.zeros((0,), dtype=torch.long)],
            [(128, 128)],
        )
        self.assertEqual(det_empty.compute()["mAP50"], 0.0)

        # Composite score & Delta_m
        comp = compute_composite_score({"cls": cls_res, "seg": seg_res, "det": det_res}, ["cls", "seg", "det"])
        self.assertGreater(comp, 0.99)
        dm = compute_delta_m(
            mtl_metrics={"cls": 0.88, "seg": 0.77, "det": 0.66},
            stl_metrics={"cls": 0.80, "seg": 0.70, "det": 0.60},
            tasks=["cls", "seg", "det"],
        )
        self.assertAlmostEqual(dm, 10.0, places=5)

        # Multi-seed summary & paired significance tests
        agg = summarize_multiseed([{"composite_score": 0.80}, {"composite_score": 0.82}, {"composite_score": 0.84}])
        self.assertAlmostEqual(agg["composite_score"]["mean"], 0.82, places=5)
        self.assertIn("±", agg["composite_score"]["formatted"])

        sig = paired_significance_test([0.85, 0.87, 0.86, 0.88, 0.865], [0.75, 0.76, 0.755, 0.77, 0.758])
        self.assertLess(sig["p_ttest"], 0.01)
        self.assertEqual(sig["sig_ttest"], "**")

        # Profiler smoke check
        model = DCMTNet(backbone_name="mobilenet_v3_large", pretrained=False, tasks=["cls", "seg", "det"], adapter_rank=16)
        prof = profile_model_efficiency(model, input_hw=(128, 128), warmup=1, iters=3)
        self.assertGreater(prof["total_params_m"], 0.0)
        self.assertGreater(prof["fps"], 0.0)


class TestEndToEndTrainerResumeAndDiagnostics(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_trainer_resume_lossless_consistency_cpu_and_diagnostics(self) -> None:
        cfg = _make_dry_run_cfg(
            model_name="dc_mtnet",
            backbone="mobilenet_v3_large",
            adapter_type="foda",
            weighting="udw",
            rectifier="lcgr",
            epochs=2,
            grad_accum_steps=2,
            amp=False,
        )
        train_ds = SyntheticMultiTaskDataset(num_samples=4, input_size=(128, 128), seed=42)
        val_ds = SyntheticMultiTaskDataset(num_samples=4, input_size=(128, 128), seed=100)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cpu = torch.device("cpu")

            # Run A: uninterrupted 2 epochs
            seed_everything(42, deterministic=True)
            m_full = build_mtl_model(cfg)
            t_full = Trainer(
                model=m_full,
                loss_bundle=build_loss_bundle(cfg, m_full.tasks),
                weighter=build_task_weighter(cfg, m_full.tasks),
                rectifier=build_grad_rectifier(cfg, m_full.tasks),
                evaluator=build_evaluator(cfg, m_full.tasks),
                cfg=cfg,
                output_dir=tmp_dir / "run_full",
                device=cpu,
            )
            tr_loader_a = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=multitask_collate_fn)
            val_loader_a = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
            res_full = t_full.fit(tr_loader_a, val_loader_a, test_loader=val_loader_a)

            for fname in ("config_resolved.yaml", "metrics_epoch.csv", "grad_conflicts.csv", "last.pth", "best.pth", "test_summary.json"):
                self.assertTrue((tmp_dir / "run_full" / fname).is_file(), f"Missing artifact: {fname}")

            # Run B: stop after 1 epoch, then resume to epoch 2
            cfg_e1 = {**cfg, "train": {**cfg["train"], "epochs": 1}}
            seed_everything(42, deterministic=True)
            m_part = build_mtl_model(cfg_e1)
            t_part = Trainer(
                model=m_part,
                loss_bundle=build_loss_bundle(cfg_e1, m_part.tasks),
                weighter=build_task_weighter(cfg_e1, m_part.tasks),
                rectifier=build_grad_rectifier(cfg_e1, m_part.tasks),
                evaluator=build_evaluator(cfg_e1, m_part.tasks),
                cfg=cfg_e1,
                output_dir=tmp_dir / "run_resume",
                device=cpu,
            )
            # Align cosine total_epochs=2 before saving epoch 1 checkpoint
            t_part.scheduler = torch.optim.lr_scheduler.LambdaLR(
                t_part.optimizer, lr_lambda=t_full.scheduler.lr_lambdas[0]
            )
            tr_loader_b1 = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=multitask_collate_fn)
            val_loader_b1 = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
            t_part.fit(tr_loader_b1, val_loader_b1)

            # Resume in a brand-new Trainer instance for epoch 2
            m_resumed = build_mtl_model(cfg)
            t_resumed = Trainer(
                model=m_resumed,
                loss_bundle=build_loss_bundle(cfg, m_resumed.tasks),
                weighter=build_task_weighter(cfg, m_resumed.tasks),
                rectifier=build_grad_rectifier(cfg, m_resumed.tasks),
                evaluator=build_evaluator(cfg, m_resumed.tasks),
                cfg=cfg,
                output_dir=tmp_dir / "run_resume",
                device=cpu,
            )
            tr_loader_b2 = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=multitask_collate_fn)
            val_loader_b2 = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
            res_resumed = t_resumed.fit(
                tr_loader_b2, val_loader_b2, test_loader=val_loader_b2, resume_path=tmp_dir / "run_resume" / "last.pth"
            )

            self.assertEqual(t_full.global_step, t_resumed.global_step)
            self.assertAlmostEqual(res_full["best_composite_score"], res_resumed["best_composite_score"], places=5)
            self.assertTrue(torch.allclose(t_full.weighter.betas, t_resumed.weighter.betas, atol=1e-5))
            for (n, p1), (_, p2) in zip(t_full.model.named_parameters(), t_resumed.model.named_parameters()):
                diff = float((p1 - p2).abs().max().item())
                self.assertLess(diff, 1e-4, f"Resume param divergence on '{n}': {diff}")

            # Verify Industrial-C evaluation + all 4 DiagnosticsEngine outputs
            evaluator = build_evaluator(cfg, m_full.tasks)
            eval_full = evaluator.evaluate(
                m_full, val_loader_a, device=cpu, use_amp=False, collect_per_sample=True, keep_vis_arrays=True
            )
            self.assertEqual(len(eval_full["per_sample"]), 4)

            ind_c = evaluator.evaluate_industrial_c(
                m_full, val_ds, device=cpu, batch_size=2, corruptions=["gaussian_noise"], severities=[1, 3], use_amp=False
            )
            self.assertIn("mRR_composite", ind_c)
            self.assertIn("gaussian_noise", ind_c["corruptions"])

            diag_dir = tmp_dir / "diagnostics"
            grad_png = DiagnosticsEngine.plot_grad_conflict_curves(
                {"DC-MTNet": tmp_dir / "run_full" / "grad_conflicts.csv"}, diag_dir / "grad_curves.png"
            )
            self.assertTrue(grad_png.is_file() and grad_png.stat().st_size > 1000)

            cka_res = DiagnosticsEngine.extract_and_plot_cka_matrices(
                m_full, val_loader_a, device=cpu, save_dir=diag_dir / "cka", max_batches=2, use_amp=False
            )
            self.assertTrue(Path(cka_res["figure_path"]).is_file())
            self.assertTrue(Path(cka_res["json_path"]).is_file())
            self.assertAlmostEqual(compute_linear_cka(np.eye(4), np.eye(4)), 1.0, places=5)

            sample_batch = next(iter(val_loader_a))
            six_png = DiagnosticsEngine.generate_six_panel_comparison(
                m_full, sample_batch, save_path=diag_dir / "six_panel.png", device=cpu, sample_idx=0
            )
            self.assertTrue(six_png.is_file() and six_png.stat().st_size > 1000)

            fail_res = DiagnosticsEngine.export_failure_cases(
                eval_full["per_sample"], save_dir=diag_dir / "failures", top_k=2
            )
            self.assertEqual(fail_res["count"], 2)
            self.assertTrue(Path(fail_res["json_path"]).is_file())
            self.assertEqual(len(fail_res["saved_images"]), 2)

    def test_trainer_cuda_amp_1epoch_dry_run_with_accum2(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        cfg = _make_dry_run_cfg(
            model_name="dc_mtnet",
            backbone="convnext_tiny",
            adapter_type="foda",
            weighting="udw",
            rectifier="lcgr",
            epochs=1,
            grad_accum_steps=2,
            amp=True,
        )
        ds = SyntheticMultiTaskDataset(num_samples=4, input_size=(128, 128), seed=42)
        loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=multitask_collate_fn)

        with tempfile.TemporaryDirectory() as tmp:
            model = build_mtl_model(cfg)
            trainer = Trainer(
                model=model,
                loss_bundle=build_loss_bundle(cfg, model.tasks),
                weighter=build_task_weighter(cfg, model.tasks),
                rectifier=build_grad_rectifier(cfg, model.tasks),
                evaluator=build_evaluator(cfg, model.tasks),
                cfg=cfg,
                output_dir=Path(tmp) / "cuda_run",
                device=torch.device("cuda"),
            )
            summary = trainer.fit(loader, loader)
            self.assertEqual(trainer.global_step, 2)  # 4 micro-batches / accum=2 => 2 optimizer steps
            self.assertGreaterEqual(summary["best_composite_score"], 0.0)
            self.assertTrue((Path(tmp) / "cuda_run" / "grad_conflicts.csv").is_file())


if __name__ == "__main__":
    unittest.main()
