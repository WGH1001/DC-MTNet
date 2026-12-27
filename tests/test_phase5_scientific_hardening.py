# -*- coding: utf-8 -*-
"""Phase 5 scientific hardening tests: asymmetric FODA, inter+intra L_orth, RPW, CKA caliber,
STL-Seg postproc baseline, FCOS P2 fallback, GradNorm positive guard, and sample-level stats."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

import aggregate_results
import eval as eval_cli
from data.datasets import SyntheticMultiTaskDataset, multitask_collate_fn
from engine.diagnostics import DiagnosticsEngine
from engine.evaluator import build_evaluator
from engine.trainer import Trainer
from losses.cls_loss import ClassificationLoss
from losses.multitask_loss import build_loss_bundle
from metrics.mtl_summary import (
    bootstrap_paired_ci,
    compute_composite_score,
    compute_sample_level_significance,
    mcnemar_test,
    paired_sample_wilcoxon,
)
from models.adapters.foda import (
    FODADetAdapter,
    FODASegAdapter,
    SemanticAwareAdapter,
    compute_stage_rank,
    compute_weight_orth_loss,
)
from models.baselines.mtl_architectures import build_mtl_model
from models.heads.fcos_head import FCOSLiteHead
from models.mtl_net import DCMTNet, build_model
from optim.grad_rectifier import build_grad_rectifier
from optim.task_weighting import GradNormWeighter, RelativeProgressWeighter, build_task_weighter
import train as train_cli
from utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_CONFIG_DIR = REPO_ROOT / "configs" / "experiments"
MODEL_CONFIG_DIR = REPO_ROOT / "configs" / "models"


class TestPhase5AsymmetricFODAAndOrthLoss(unittest.TestCase):
    def test_asymmetric_three_task_foda_ablation_and_4backbone_capacity_budget(self) -> None:
        # 1) Channel capacity clamping guarantees num_tasks * r_s <= C_s across all 4 backbones
        for cfg_name in (
            "dc_mtnet_convnext.yaml",
            "dc_mtnet_swin.yaml",
            "dc_mtnet_resnet34.yaml",
            "dc_mtnet_mobilenet.yaml",
        ):
            cfg = load_config(MODEL_CONFIG_DIR / cfg_name)
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            ranks = model.adapter_bank.stage_ranks
            chans = model.backbone.out_channels
            for r_s, c_s in zip(ranks, chans):
                self.assertLessEqual(3 * r_s, c_s, f"Capacity overflow in {cfg_name}: 3*{r_s} > {c_s}")
                self.assertEqual(r_s % 4, 0, f"Rank {r_s} not multiple of 4 in {cfg_name}")
            stats = model.get_adapter_param_stats()
            self.assertLess(
                stats["adapter_ratio_pct"],
                5.0,
                f"{cfg_name} adapter ratio {stats['adapter_ratio_pct']:.2f}% >= 5%",
            )

            # Verify truly asymmetric adapter classes per task
            st0 = model.adapter_bank.stage_adapters[0]
            self.assertIsInstance(st0["cls"], SemanticAwareAdapter)
            self.assertIsInstance(st0["seg"], FODASegAdapter)
            self.assertIsInstance(st0["det"], FODADetAdapter)
            self.assertAlmostEqual(float(st0["cls"].gamma.item()), 0.05, places=5)
            self.assertAlmostEqual(float(st0["seg"].gamma.item()), 0.05, places=5)
            self.assertAlmostEqual(float(st0["det"].gamma.item()), 0.05, places=5)

        # 2) Forward pass & ablation switches (use_haar on seg, use_strip on det)
        x = torch.randn(1, 3, 128, 160)  # non-square check for axial coordinate pooling
        for use_haar, use_strip in ((True, True), (False, True), (True, False), (False, False)):
            m = DCMTNet(
                backbone_name="resnet34",
                pretrained=False,
                tasks=["cls", "seg", "det"],
                adapter_rank=16,
                use_haar=use_haar,
                use_strip=use_strip,
            )
            out = m(x, return_diagnostics=True)
            self.assertEqual(tuple(out["cls"].shape), (1, 3))
            self.assertEqual(tuple(out["seg"].shape), (1, 4, 128, 160))
            self.assertEqual(len(out["det"]["cls_logits"]), 4)
            st0 = m.adapter_bank.stage_adapters[0]
            self.assertEqual(st0["seg"].dwt is not None, use_haar)
            self.assertEqual(st0["det"].strip_h is not None, use_strip)
            self.assertEqual(out["diagnostics"]["haar_high_freq"]["seg"][0] is not None, use_haar)

    def test_corrected_orth_loss_penalizes_1d_rank_collapse_and_zero_backbone_grad(self) -> None:
        dev = torch.device("cpu")
        c_dim, r_dim = 64, 16
        # Build mutually orthogonal full-rank orthonormal bases for 3 tasks -> L_orth == 0
        q, _ = torch.linalg.qr(torch.randn(c_dim, 3 * r_dim))
        w_ortho = {
            "cls": q[:, 0:r_dim].unsqueeze(-1).unsqueeze(-1),
            "seg": q[:, r_dim : 2 * r_dim].unsqueeze(-1).unsqueeze(-1),
            "det": q[:, 2 * r_dim : 3 * r_dim].unsqueeze(-1).unsqueeze(-1),
        }
        l_ideal = compute_weight_orth_loss([w_ortho], device=dev)
        self.assertLess(float(l_ideal.item()), 1e-5)

        # Build 1D rank-collapsed matrices (3 orthogonal 1D rays repeated r_dim times):
        # Old inter-only loss gave 0.0; corrected inter+intra loss must strongly penalize (~ r_dim - 1)!
        e0, e1, e2 = q[:, 0:1], q[:, 1:2], q[:, 2:3]
        w_collapsed = {
            "cls": e0.repeat(1, r_dim).unsqueeze(-1).unsqueeze(-1),
            "seg": e1.repeat(1, r_dim).unsqueeze(-1).unsqueeze(-1),
            "det": e2.repeat(1, r_dim).unsqueeze(-1).unsqueeze(-1),
        }
        l_collapsed = compute_weight_orth_loss([w_collapsed], device=dev)
        self.assertAlmostEqual(float(l_collapsed.item()), float(r_dim - 1), places=4)

        # Verify non-degenerate deep-stage gradient magnitude & strictly zero shared backbone grad
        torch.manual_seed(42)
        model = DCMTNet(backbone_name="convnext_tiny", pretrained=False, tasks=["cls", "seg", "det"])
        x = torch.randn(1, 3, 128, 128)
        out = model(x)
        l_orth = out["l_orth"]
        self.assertGreater(float(l_orth.item()), 0.1)  # 60x stronger than old ~0.0049

        model.zero_grad(set_to_none=True)
        (0.05 * l_orth).backward()
        for name, p in model.backbone.named_parameters():
            self.assertIsNone(p.grad, f"Backbone param '{name}' received grad from L_orth!")
        for s_idx, st_mod in enumerate(model.adapter_bank.stage_adapters):
            for t in ("cls", "seg", "det"):
                g = st_mod[t].up_proj.weight.grad
                self.assertIsNotNone(g)
                self.assertGreater(float(g.norm().item()), 1e-4, f"Vanishing L_orth grad at stage {s_idx + 1}/{t}")


class TestPhase5RPWGradNormAndLabelSmoothing(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_rpw_positive_step_anchoring_clamping_and_downweighting_saturated_task(self) -> None:
        rpw = RelativeProgressWeighter(
            tasks=["cls", "seg", "det"],
            anchor_steps=4,
            gamma=1.0,
            ema_alpha=1.0,
            min_weight=0.25,
            max_weight=2.0,
        )
        # All-negative detection steps must NOT advance anchoring
        for _ in range(5):
            rpw.observe_step(
                {"cls": torch.tensor(0.5), "seg": torch.tensor(0.5), "det": torch.tensor(0.05)},
                {"det_num_pos": 0.0},
            )
        self.assertFalse(rpw.is_anchored)
        self.assertEqual(rpw.anchor_counts["det"], 0)

        # First 3 positive steps still anchoring -> weights stay equal 1.0
        for _ in range(3):
            rpw.observe_step(
                {"cls": torch.tensor(1.0), "seg": torch.tensor(1.0), "det": torch.tensor(2.0)},
                {"det_num_pos": 5.0},
            )
        self.assertFalse(rpw.is_anchored)
        rpw.on_epoch_end({"cls": 0.02, "seg": 0.8, "det": 1.8})
        self.assertTrue(torch.allclose(rpw.task_weights, torch.ones(3)))

        # 4th positive step completes anchoring; finish anchoring epoch (weights stay 1.0)
        rpw.observe_step(
            {"cls": torch.tensor(1.0), "seg": torch.tensor(1.0), "det": torch.tensor(2.0)},
            {"det_num_pos": 4.0},
        )
        self.assertTrue(rpw.is_anchored)
        self.assertAlmostEqual(rpw.init_losses["cls"], 1.0, places=5)
        self.assertAlmostEqual(rpw.init_losses["det"], 2.0, places=5)
        rpw.on_epoch_end({"cls": 1.0, "seg": 1.0, "det": 2.0})
        self.assertTrue(torch.allclose(rpw.task_weights, torch.ones(3)))

        # Next epoch (fallback path with epoch_valid_counts == 0):
        # Saturated/overfitting cls (0.01 / 1.0 = 0.01) vs slower seg (0.7) & det (1.8 / 2.0 = 0.9)
        rpw.on_epoch_end({"cls": 0.01, "seg": 0.70, "det": 1.80})
        w = rpw.task_weights.tolist()
        self.assertAlmostEqual(sum(w), 3.0, places=4)
        for wv in w:
            self.assertGreaterEqual(wv, 0.25 - 1e-5)
            self.assertLessEqual(wv, 2.0 + 1e-5)
        # Saturated cls is clamped down to min_weight=0.25; det > seg > cls
        self.assertAlmostEqual(w[0], 0.25, places=4)
        self.assertGreater(w[2], w[1])
        self.assertGreater(w[1], w[0])

        # Verify legacy 'udw' and default 'rpw' both map to RelativeProgressWeighter
        self.assertIsInstance(build_task_weighter({"optim": {"weighting": {"method": "rpw"}}}, ["cls", "seg"]), RelativeProgressWeighter)
        self.assertIsInstance(build_task_weighter({"optim": {"weighting": {"method": "udw"}}}, ["cls", "seg"]), RelativeProgressWeighter)

    def test_rpw_cuda_resume_restores_all_extra_state(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        cfg = load_config(EXP_CONFIG_DIR / "e1_neu_seg_dc_mtnet.yaml")
        cfg["model"]["pretrained"] = False
        cfg["model"]["backbone"] = "mobilenet_v3_large"
        cfg["model"]["adapter"]["rank"] = 16
        cfg["model"]["heads"]["cls"]["hidden_dim"] = 64
        cfg["model"]["heads"]["seg"]["fpn_dim"] = 64
        cfg["model"]["heads"]["det"]["fpn_dim"] = 64
        cfg["optim"]["weighting"]["anchor_steps"] = 2
        cfg["train"]["epochs"] = 1
        cfg["train"]["batch_size"] = 2
        cfg["train"]["grad_accum_steps"] = 1
        cfg["train"]["use_tensorboard"] = False

        ds = SyntheticMultiTaskDataset(num_samples=4, input_size=(128, 128), seed=42)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
        dev = torch.device("cuda")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "rpw_cuda_resume"
            m1 = build_mtl_model(cfg)
            w1 = build_task_weighter(cfg, m1.tasks)
            self.assertIsInstance(w1, RelativeProgressWeighter)
            t1 = Trainer(
                model=m1,
                loss_bundle=build_loss_bundle(cfg, m1.tasks),
                weighter=w1,
                rectifier=build_grad_rectifier(cfg, m1.tasks),
                evaluator=build_evaluator(cfg, m1.tasks),
                cfg=cfg,
                output_dir=run_dir,
                device=dev,
            )
            t1.fit(loader, loader)
            saved_extra = t1.weighter.get_extra_state()
            saved_weights = t1.weighter.task_weights.detach().cpu().clone()

            cfg2 = {**cfg, "train": {**cfg["train"], "epochs": 2}}
            m2 = build_mtl_model(cfg2)
            w2 = build_task_weighter(cfg2, m2.tasks)
            t2 = Trainer(
                model=m2,
                loss_bundle=build_loss_bundle(cfg2, m2.tasks),
                weighter=w2,
                rectifier=build_grad_rectifier(cfg2, m2.tasks),
                evaluator=build_evaluator(cfg2, m2.tasks),
                cfg=cfg2,
                output_dir=run_dir,
                device=dev,
            )
            t2.resume(run_dir / "last.pth")
            self.assertEqual(t2.weighter.get_extra_state(), saved_extra)
            self.assertTrue(torch.allclose(t2.weighter.task_weights.detach().cpu(), saved_weights))
            summary = t2.fit(loader, loader, test_loader=loader, resume_path=run_dir / "last.pth")
            self.assertTrue((run_dir / "per_sample_eval.json").is_file())
            self.assertIsNotNone(summary["test_metrics"])

    def test_gradnorm_skips_init_on_all_negative_det_batch_and_bce_smoothing(self) -> None:
        model = DCMTNet(backbone_name="mobilenet_v3_large", pretrained=False, tasks=["cls", "det"], adapter_rank=8)
        gn = GradNormWeighter(tasks=["cls", "det"])
        x = torch.randn(1, 3, 128, 128)
        out = model(x)
        raw_l = {
            "cls": out["cls"].pow(2).mean(),
            "det": sum(t.pow(2).mean() for t in out["det"]["cls_logits"]),
        }
        stage4 = model.get_backbone_stage_params()["stage4"]

        # All-negative batch -> init_losses MUST remain None
        gn.update_weights(raw_l, stage4, has_det_pos=False)
        self.assertIsNone(gn.init_losses)

        # Positive batch -> init_losses locks immediately
        gn.update_weights(raw_l, stage4, has_det_pos=True)
        self.assertIsNotNone(gn.init_losses)

        # Mild label smoothing (0.02) active for binary & multilabel
        cls_bin = ClassificationLoss(cls_mode="binary", binary_label_smoothing=0.02)
        cls_bin_no = ClassificationLoss(cls_mode="binary", binary_label_smoothing=0.0)
        logits_hi = torch.tensor([[10.0], [-10.0]])
        targets = torch.tensor([[1.0], [0.0]])
        l_smooth, _ = cls_bin(logits_hi, targets)
        l_raw, _ = cls_bin_no(logits_hi, targets)
        self.assertGreater(float(l_smooth.item()), float(l_raw.item()))

        # Severstal dataset config has sqrt(N_neg/N_pos) cls_pos_weight
        sev_cfg = load_config(REPO_ROOT / "configs" / "datasets" / "severstal.yaml")
        self.assertEqual(sev_cfg["data"]["cls_pos_weight"], [3.6, 7.0, 1.2, 3.8])


class TestPhase5CKAFcosPostprocAndSampleStats(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_cka_uses_task_output_feats_same_caliber_and_exports_delta_stages(self) -> None:
        ds = SyntheticMultiTaskDataset(num_samples=4, input_size=(128, 128), seed=42)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)

        # 1) Hard-Sharing: task_output_feats identical across tasks -> all 1.00
        hs_cfg = load_config(EXP_CONFIG_DIR / "e1_mtl_hard_sharing.yaml")
        hs_cfg["model"]["pretrained"] = False
        hs_cfg["model"]["backbone"] = "resnet34"
        hs_model = build_mtl_model(hs_cfg).eval()

        # 2) Untrained DC-MTNet: task_output_feats (F + 0.05*delta) stays high (>0.95) rather than
        #    falsely dropping to ~0.5 on intermediate u_t; delta_stages records adapter residual CKA
        dc_cfg = load_config(EXP_CONFIG_DIR / "e1_neu_seg_dc_mtnet.yaml")
        dc_cfg["model"]["pretrained"] = False
        dc_cfg["model"]["backbone"] = "resnet34"
        dc_model = build_mtl_model(dc_cfg).eval()

        with tempfile.TemporaryDirectory() as tmp:
            cka_hs = DiagnosticsEngine.extract_and_plot_cka_matrices(
                hs_model, loader, torch.device("cpu"), Path(tmp) / "hs", max_batches=2, use_amp=False
            )
            self.assertEqual(cka_hs["cka_summary"]["caliber"], "task_output_feats")
            self.assertNotIn("delta_stages", cka_hs["cka_summary"])
            for mat in cka_hs["cka_summary"]["stages"].values():
                self.assertTrue(np.allclose(np.asarray(mat), np.ones((3, 3)), atol=1e-4))

            cka_dc = DiagnosticsEngine.extract_and_plot_cka_matrices(
                dc_model, loader, torch.device("cpu"), Path(tmp) / "dc", max_batches=2, use_amp=False
            )
            self.assertEqual(cka_dc["cka_summary"]["caliber"], "task_output_feats")
            self.assertIn("delta_stages", cka_dc["cka_summary"])
            self.assertEqual(len(cka_dc["cka_summary"]["delta_stages"]), 4)
            # Final head-input features at init should remain close to shared backbone (not bogus ~0.5!)
            for st_name, mat in cka_dc["cka_summary"]["stages"].items():
                arr = np.asarray(mat)
                self.assertGreater(float(arr.min()), 0.85, f"Untrained DC-MTNet head-input CKA unexpectedly low at {st_name}: {arr}")

    def test_fcos_tiny_box_strictly_falls_back_to_p2_and_floors_ctr_target(self) -> None:
        head = FCOSLiteHead(in_channels=[64, 128, 256, 512], num_classes=3, use_mask_guided_assign=False)
        level_shapes = [(64, 64), (32, 32), (16, 16), (8, 8)]  # 256x256
        locs = head.compute_locations(level_shapes, device=torch.device("cpu"))
        n_p2 = locs[0].shape[0]  # 4096 locations on P2 (stride=4)

        # Tiny 2x2 box located strictly BETWEEN P2 grid centers (e.g. x in [12.1, 13.9], y in [12.1, 13.9])
        # P2 grid centers are at 2, 6, 10, 14, ... so center (13.0, 13.0) has NO grid point inside box!
        tiny_box = [torch.tensor([[12.1, 12.1, 13.9, 13.9]], dtype=torch.float32)]
        tiny_lbl = [torch.tensor([1], dtype=torch.long)]

        assigned = head.assign_targets(locs, tiny_box, tiny_lbl)
        pos_indices = torch.where(assigned["pos_mask"][0])[0]
        self.assertEqual(pos_indices.numel(), 1)
        pos_idx = int(pos_indices[0].item())
        # Must strictly fall on P2 (index < n_p2), NEVER on P3/P4/P5
        self.assertLess(pos_idx, n_p2, f"Tiny box fell back to non-P2 index {pos_idx} >= {n_p2}")
        # Out-of-box fallback ctr_target must be floored at >= 0.25 (preventing crushed CIoU weight)
        ctr_val = float(assigned["ctr_targets"][0, pos_idx].item())
        self.assertGreaterEqual(ctr_val, 0.25 - 1e-6)

    def test_eval_cli_seg_postproc_baseline_closed_loop(self) -> None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "e1_neu_seg_stl_seg" / "seed_42"
            train_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e1_stl_seg.yaml"),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--output-dir", str(run_dir),
                    "--override",
                    "model.backbone=mobilenet_v3_large",
                    "model.heads.seg.fpn_dim=64",
                    "train.batch_size=2",
                    "experiment.name=e1_neu_seg_stl_seg",
                ]
            )
            orig_summary = (run_dir / "test_summary.json").read_text(encoding="utf-8")

            eval_cli.main(
                [
                    "--config", str(run_dir / "config_resolved.yaml"),
                    "--checkpoint", str(run_dir / "best.pth"),
                    "--output-dir", str(run_dir),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--seg-postproc-eval",
                ]
            )
            # Original STL-Seg test_summary.json must remain untouched
            self.assertEqual((run_dir / "test_summary.json").read_text(encoding="utf-8"), orig_summary)

            post_p = run_dir / "seg_postproc_summary.json"
            self.assertTrue(post_p.is_file())
            self.assertTrue((run_dir / "seg_postproc_per_sample.json").is_file())
            post = json.loads(post_p.read_text(encoding="utf-8"))
            self.assertEqual(post["experiment_name"], "e1_neu_seg_stl_seg_postproc")
            self.assertEqual(post["tasks"], ["cls", "seg", "det"])
            self.assertIn("cls", post["test_metrics"])
            self.assertIn("seg", post["test_metrics"])
            self.assertIn("det", post["test_metrics"])
            self.assertGreater(post["timing"]["end_to_end_fps"], 0.0)
            self.assertGreaterEqual(post["timing"]["avg_postproc_ms"], 0.0)

    def test_sample_level_stats_and_aggregate_results_integration(self) -> None:
        # 1) Direct unit tests for Wilcoxon, McNemar, Bootstrap 95% CI
        rng = np.random.default_rng(42)
        n = 60
        dice_ref = np.clip(0.82 + rng.normal(0.0, 0.05, size=n), 0.0, 1.0)
        dice_oth = np.clip(dice_ref - 0.08 + rng.normal(0.0, 0.02, size=n), 0.0, 1.0)
        wil = paired_sample_wilcoxon(dice_ref, dice_oth)
        self.assertLess(wil["p_wilcoxon"], 0.01)
        self.assertEqual(wil["sig_dir"], "+**")

        boot = bootstrap_paired_ci(dice_ref, dice_oth, n_resamples=1000, seed=42)
        self.assertTrue(boot["significant"])
        self.assertGreater(boot["ci_low"], 0.0)

        cls_ref = [True] * 55 + [False] * 5
        cls_oth = [True] * 40 + [False] * 20
        mcn = mcnemar_test(cls_ref, cls_oth)
        self.assertEqual(mcn["n10"], 15)
        self.assertEqual(mcn["n01"], 0)
        self.assertLess(mcn["p_mcnemar"], 0.01)
        self.assertEqual(mcn["sig_dir"], "+**")

        # 2) End-to-end aggregate_results.py with per_sample_eval.json (no 3-seed Wilcoxon column!)
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "outputs"
            for exp, m_name, adp, rect, d_arr, c_arr in (
                ("e1_neu_seg_dc_mtnet", "dc_mtnet", "foda", "lcgr", dice_ref, cls_ref),
                ("e1_neu_seg_hard_sharing", "hard_sharing", "none", "none", dice_oth, cls_oth),
            ):
                rdir = out_root / exp / "seed_42"
                rdir.mkdir(parents=True, exist_ok=True)
                metrics = {
                    "cls": {"macro_f1": float(np.mean(c_arr))},
                    "seg": {"fg_iou": float(np.mean(d_arr)) * 0.9, "mIoU": 0.85},
                    "det": {"mAP50": 0.72 if exp.endswith("dc_mtnet") else 0.64},
                }
                comp = compute_composite_score(metrics, ["cls", "seg", "det"])
                (rdir / "test_summary.json").write_text(
                    json.dumps(
                        {
                            "experiment_name": exp,
                            "dataset": "neu_seg",
                            "model_name": m_name,
                            "backbone": "convnext_tiny",
                            "adapter_type": adp,
                            "weighting_method": "rpw" if rect == "lcgr" else "equal",
                            "rectifier_method": rect,
                            "seed": 42,
                            "tasks": ["cls", "seg", "det"],
                            "det_eval_backend": "pycocotools",
                            "best_composite_score": comp,
                            "test_metrics": {**metrics, "composite_score": comp},
                        }
                    ),
                    encoding="utf-8",
                )
                per_s = [
                    {
                        "sample_id": f"test_{i:04d}",
                        "cls_correct": bool(c_arr[i]),
                        "sample_fg_dice": float(d_arr[i]),
                        "missed_gt_boxes": 0,
                    }
                    for i in range(n)
                ]
                (rdir / "per_sample_eval.json").write_text(json.dumps(per_s), encoding="utf-8")

            agg = aggregate_results.aggregate_outputs(
                outputs_dir=out_root, save_dir=Path(tmp) / "summary", seeds_filter=[42]
            )
            hs_g = next(g for g in agg["groups"] if g["experiment_name"] == "e1_neu_seg_hard_sharing")
            s_sig = hs_g["sample_significance_vs_ref"]
            self.assertIsNotNone(s_sig)
            self.assertEqual(s_sig["n_matched_samples"], n)
            self.assertLess(s_sig["seg_fg_dice"]["p_wilcoxon"], 0.01)
            self.assertGreater(s_sig["seg_fg_dice"]["bootstrap_95ci"]["ci_low"], 0.0)
            self.assertLess(s_sig["cls_correct"]["p_mcnemar"], 0.01)

            with Path(agg["csv_path"]).open("r", encoding="utf-8") as f:
                headers = next(csv.reader(f))
            self.assertNotIn("p_wilcoxon_vs_ref", headers)
            self.assertIn("p_wilcoxon_dice", headers)
            self.assertIn("p_mcnemar_cls", headers)
            self.assertIn("dice_diff_95ci", headers)

            md = Path(agg["md_path"]).read_text(encoding="utf-8")
            self.assertIn("Wilcoxon(Dice)", md)
            self.assertIn("McNemar(Cls)", md)
            self.assertIn("+**", md)

            tex = Path(agg["tex_path"]).read_text(encoding="utf-8")
            self.assertIn("Wilcoxon", tex)
            self.assertIn("$^{+**}$", tex)

    def test_rpw_same_distribution_epoch_averaging_ignores_all_negative_batches(self) -> None:
        rpw = RelativeProgressWeighter(
            tasks=["cls", "seg", "det"],
            anchor_steps=4,
            gamma=1.0,
            ema_alpha=1.0,
            min_weight=0.25,
            max_weight=2.0,
        )
        # Anchor over 4 positive batches: L0 = (1.0, 1.0, 2.0)
        for _ in range(4):
            rpw.observe_step(
                {"cls": torch.tensor(1.0), "seg": torch.tensor(1.0), "det": torch.tensor(2.0)},
                {"det_num_pos": 4.0},
            )
        self.assertTrue(rpw.is_anchored)
        # End anchoring epoch (clears epoch_valid_sums/counts cleanly)
        rpw.on_epoch_end({"cls": 1.0, "seg": 1.0, "det": 2.0})
        self.assertEqual(rpw.epoch_valid_counts, {"cls": 0, "seg": 0, "det": 0})

        # Next epoch: 50% positive batches (L_det=1.6) interleaved with 50% all-negative batches (L_det=0.01)
        for _ in range(4):
            rpw.observe_step(
                {"cls": torch.tensor(0.2), "seg": torch.tensor(0.8), "det": torch.tensor(1.6)},
                {"det_num_pos": 3.0},
            )
            rpw.observe_step(
                {"cls": torch.tensor(0.2), "seg": torch.tensor(0.05), "det": torch.tensor(0.01)},
                {"det_num_pos": 0.0},
            )

        # Mid-epoch extra state must preserve epoch_valid_sums/counts across state_dict round-trip
        snap = rpw.state_dict()
        rpw_clone = RelativeProgressWeighter(tasks=["cls", "seg", "det"], anchor_steps=4, ema_alpha=1.0)
        rpw_clone.load_state_dict(snap)
        self.assertEqual(rpw_clone.epoch_valid_counts, {"cls": 4, "seg": 4, "det": 4})

        # Pass diluted all-batch mean (det=0.805); RPW must use positive-only average (det=1.6 -> d_det=0.80)
        rpw.on_epoch_end({"cls": 0.2, "seg": 0.425, "det": 0.805})
        self.assertAlmostEqual(rpw.ema_losses["det"], 0.80, places=5)
        self.assertAlmostEqual(rpw.ema_losses["seg"], 0.80, places=5)
        self.assertAlmostEqual(rpw.ema_losses["cls"], 0.20, places=5)
        self.assertEqual(rpw.epoch_valid_counts, {"cls": 0, "seg": 0, "det": 0})
        w = rpw.task_weights.tolist()
        self.assertAlmostEqual(w[1], w[2], places=5)
        self.assertGreater(w[2], w[0])

    def test_seg_postproc_slender_fg_scoring_and_min_area_denoising(self) -> None:
        from data.mask_to_box import MorphBoxConfig
        from engine.evaluator import Evaluator

        # Build deterministic mock STL-Seg model for 2 binary-seg images (128x128):
        # - Sample 0: normal image with 1 isolated noise pixel (< min_area_px=16) predicted at logit=+6.0
        # - Sample 1: slender diagonal scratch (20,20)->(90,90) occupying <5% of its 71x71 bbox, logit=+4.0 on fg, -4.0 on bg
        logits = torch.full((2, 1, 128, 128), -4.0, dtype=torch.float32)
        logits[0, 0, 50, 50] = 6.0  # 1-px isolated noise on normal image
        gt_masks = torch.zeros((2, 128, 128), dtype=torch.long)
        for p in range(20, 91):
            logits[1, 0, p : p + 2, p : p + 2] = 4.0
            gt_masks[1, p : p + 2, p : p + 2] = 1

        class _MockSegModel(torch.nn.Module):
            def __init__(self, fixed_logits: torch.Tensor) -> None:
                super().__init__()
                self.heads = torch.nn.ModuleDict({"seg": torch.nn.Identity()})
                self.register_buffer("fixed_logits", fixed_logits)

            def forward(self, x: torch.Tensor, return_diagnostics: bool = False):
                return {"seg": self.fixed_logits[: x.shape[0]].to(x.device)}

        mock_batch = {
            "images": torch.zeros((2, 3, 128, 128), dtype=torch.float32),
            "cls_targets": torch.tensor([[0.0], [1.0]], dtype=torch.float32),
            "seg_masks": gt_masks,
            "det_boxes": [
                torch.zeros((0, 4), dtype=torch.float32),
                torch.tensor([[20.0, 20.0, 92.0, 92.0]], dtype=torch.float32),
            ],
            "det_labels": [
                torch.zeros((0,), dtype=torch.long),
                torch.tensor([0], dtype=torch.long),
            ],
            "meta": [
                {"sample_id": "normal_noise1px", "image_rel_path": "0.png"},
                {"sample_id": "slender_scratch", "image_rel_path": "1.png"},
            ],
        }

        # Intercept decoded box score by wrapping DetectionMeter.update cleanly via direct verification
        model = _MockSegModel(logits)
        ev = Evaluator(tasks=["cls", "seg", "det"], cls_mode="binary", num_cls_classes=1, num_seg_classes=1, num_det_classes=1)

        captured_scores = []
        from metrics.det_metrics import DetectionMeter
        orig_update = DetectionMeter.update

        def _spy_update(self_m, decoded_preds, *a, **kw):
            for dp in decoded_preds:
                captured_scores.append(dp["scores"].detach().cpu().numpy().tolist())
            return orig_update(self_m, decoded_preds, *a, **kw)

        DetectionMeter.update = _spy_update
        try:
            res = ev.evaluate_seg_postproc(
                model=model,
                dataloader=[mock_batch],
                device=torch.device("cpu"),
                morph_cfg=MorphBoxConfig(close_kernel=3, min_area_px=16),
                use_amp=False,
                collect_per_sample=True,
            )
        finally:
            DetectionMeter.update = orig_update

        # 1) Isolated 1-px noise (< min_area_px=16) must NOT trigger false positive classification or box
        self.assertTrue(res["per_sample"][0]["cls_correct"])
        self.assertTrue(res["per_sample"][1]["cls_correct"])
        self.assertAlmostEqual(res["cls"]["acc"], 1.0, places=5)
        self.assertAlmostEqual(res["cls"]["macro_f1"], 1.0, places=5)
        self.assertEqual(captured_scores[0], [])

        # 2) Slender diagonal scratch box score uses foreground-pixel mean (~sigmoid(4)=0.982), NOT diluted bbox mean (<0.10)
        self.assertEqual(len(captured_scores[1]), 1)
        self.assertGreater(captured_scores[1][0], 0.95)
        self.assertGreater(res["det"]["mAP50"], 0.99)

    def test_wave1_script_contains_2x2_factorial_controls_and_postproc_lf(self) -> None:
        w1 = REPO_ROOT / "scripts" / "featurize" / "run_wave1_validate.sh"
        raw = w1.read_bytes()
        self.assertNotIn(b"\r\n", raw, "CRLF detected in run_wave1_validate.sh!")
        txt = raw.decode("utf-8")
        for token in (
            "--seg-postproc-eval",
            "e1_neu_seg_hard_sharing_lcgr_rpw",
            "e1_neu_seg_foda_equal",
            "e1_neu_seg_foda_pcgrad",
            "e1_kolektor_sdd2_hard_sharing_lcgr_rpw",
            "e1_kolektor_sdd2_foda_equal",
            "e1_kolektor_sdd2_foda_pcgrad",
        ):
            self.assertIn(token, txt)


if __name__ == "__main__":
    unittest.main()
