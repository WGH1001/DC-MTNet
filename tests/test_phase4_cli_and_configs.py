# -*- coding: utf-8 -*-
"""Phase 4 tests: zero-dangling E1-E7 YAML matrix, fg_iou composite score, det backend, full CLI closed-loop."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import tempfile
import unittest

import torch

import aggregate_results
import diagnose
from engine.diagnostics import DiagnosticsEngine
from engine.evaluator import build_evaluator
import eval as eval_cli
from losses.multitask_loss import build_loss_bundle
from metrics.det_metrics import DetectionMeter
from metrics.mtl_summary import compute_composite_score
from metrics.seg_metrics import SegmentationMeter
from models.baselines.mtl_architectures import CrossStitchNet, build_mtl_model
from models.mtl_net import DCMTNet
import numpy as np
from optim.grad_rectifier import build_grad_rectifier
from optim.task_weighting import GradNormWeighter, build_task_weighter
import train as train_cli
from utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_CONFIG_DIR = REPO_ROOT / "configs" / "experiments"
FEATURIZE_DIR = REPO_ROOT / "scripts" / "featurize"


class TestExperimentYamlMatrixZeroDangling(unittest.TestCase):
    def test_all_experiment_yamls_instantiate_cleanly_and_respect_e1_fairness(self) -> None:
        yaml_files = sorted(EXP_CONFIG_DIR.glob("*.yaml"))
        self.assertGreaterEqual(
            len(yaml_files),
            45,
            f"Expected complete E1-E7 YAML matrix (>=45 configs), found {len(yaml_files)}",
        )

        for yml in yaml_files:
            cfg = load_config(yml)
            cfg.setdefault("model", {})["pretrained"] = False

            # Verify split_file referenced by every experiment exists in data/splits/
            split_rel = cfg.get("data", {}).get("split_file")
            self.assertTrue(split_rel, f"Missing data.split_file in {yml.name}")
            self.assertTrue(
                (REPO_ROOT / split_rel).is_file(),
                f"Dangling split_file '{split_rel}' in {yml.name}",
            )

            # Enforce E1 absolute fairness: use_mask_guided_assign MUST be False
            det_mask_flag = bool(cfg.get("model", {}).get("heads", {}).get("det", {}).get("use_mask_guided_assign", False))
            if yml.name.startswith("e1_"):
                self.assertFalse(det_mask_flag, f"E1 config {yml.name} must keep use_mask_guided_assign=False!")
            if yml.name == "e2_ablation_mask_guided_assign.yaml":
                self.assertTrue(det_mask_flag, "E2 mask-guided ablation must set use_mask_guided_assign=True!")

            # Verify every single factory builds cleanly (ZERO dangling names/keys)
            # Swap heavy cross_stitch convnext to mobilenet only for fast instantiation? No, CPU init is fast
            if cfg["model"].get("name") == "cross_stitch":
                cfg["model"]["backbone"] = "mobilenet_v3_large"
            model = build_mtl_model(cfg)
            tasks = list(model.tasks)
            self.assertGreater(len(tasks), 0, f"No active tasks in {yml.name}")

            if yml.name == "e1_pku_pcb_dc_mtnet.yaml":
                self.assertFalse(model.has_mask)
                self.assertEqual(tasks, ["cls", "det"])
                self.assertFalse(model.effective_mask_guided_assign)

            _ = build_loss_bundle(cfg, tasks)
            _ = build_task_weighter(cfg, tasks)
            _ = build_grad_rectifier(cfg, tasks)
            _ = build_evaluator(cfg, tasks)

            del model
        gc.collect()


class TestPhase3HardeningMetricsAndBackend(unittest.TestCase):
    def test_composite_score_uses_fg_iou_preventing_background_inflation(self) -> None:
        # Simulate KolektorSDD2 / Severstal: 99% background, 1% foreground defect
        # A collapsed model predicting all-background achieves mIoU ~ 0.495 but fg_iou == 0.0!
        seg_meter = SegmentationMeter(num_classes=1)
        gt = torch.zeros((2, 64, 64), dtype=torch.long)
        gt[0, 10:18, 10:18] = 1  # ~0.8% foreground
        all_bg_logits = torch.full((2, 1, 64, 64), -10.0)  # predicts strictly background
        seg_meter.update(all_bg_logits, gt)
        seg_res = seg_meter.compute()

        self.assertGreater(seg_res["mIoU"], 0.45)
        self.assertEqual(seg_res["fg_iou"], 0.0)
        self.assertEqual(seg_res["fg_mIoU"], 0.0)
        self.assertEqual(compute_composite_score({"seg": seg_res}, ["seg"]), 0.0)

        # Verify DetectionMeter records explicit backend string
        det_m = DetectionMeter(num_classes=2)
        det_m.update(
            [{"boxes": torch.tensor([[5.0, 5.0, 20.0, 20.0]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}],
            [torch.tensor([[5.0, 5.0, 20.0, 20.0]])],
            [torch.tensor([0])],
            [(64, 64)],
        )
        det_res = det_m.compute()
        self.assertIn(det_res["backend"], ("pycocotools", "numpy_fallback"))


class TestEndToEndCLIClosedLoop(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_full_cli_pipeline_train_eval_diagnose_transfer_aggregate(self) -> None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        common_fast = [
            "model.backbone=mobilenet_v3_large",
            "model.adapter.rank=16",
            "model.heads.cls.hidden_dim=64",
            "model.heads.seg.fpn_dim=64",
            "model.heads.det.fpn_dim=64",
            "train.batch_size=2",
            "train.grad_accum_steps=1",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_root = tmp_dir / "outputs"

            # 1) Train DC-MTNet (seeds 42 & 3407) + Hard-Sharing (seeds 42 & 3407) + 3 STLs (seed 42)
            dc_s42 = out_root / "e1_neu_seg_dc_mtnet" / "seed_42"
            dc_s3407 = out_root / "e1_neu_seg_dc_mtnet" / "seed_3407"
            hs_s42 = out_root / "e1_neu_seg_hard_sharing" / "seed_42"
            hs_s3407 = out_root / "e1_neu_seg_hard_sharing" / "seed_3407"

            train_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e1_neu_seg_dc_mtnet.yaml"),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--output-dir", str(dc_s42),
                    "--override", *common_fast, "train.seed=42",
                ]
            )
            self.assertTrue((dc_s42 / "best.pth").is_file())
            self.assertTrue((dc_s42 / "grad_conflicts.csv").is_file())
            with (dc_s42 / "test_summary.json").open("r", encoding="utf-8") as f:
                s42 = json.load(f)
            self.assertIn(s42["det_eval_backend"], ("pycocotools", "numpy_fallback"))

            train_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e1_neu_seg_dc_mtnet.yaml"),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--output-dir", str(dc_s3407),
                    "--override", *common_fast, "train.seed=3407",
                ]
            )

            for seed, hs_dir in ((42, hs_s42), (3407, hs_s3407)):
                train_cli.main(
                    [
                        "--config", str(EXP_CONFIG_DIR / "e1_mtl_hard_sharing.yaml"),
                        "--dry-run", "--dry-run-size", "128",
                        "--device", device_str,
                        "--output-dir", str(hs_dir),
                        "--override", *common_fast, f"train.seed={seed}", "experiment.name=e1_neu_seg_hard_sharing",
                    ]
                )

            for stl_name, stl_cfg in (
                ("e1_neu_seg_stl_cls", "e1_stl_cls.yaml"),
                ("e1_neu_seg_stl_seg", "e1_stl_seg.yaml"),
                ("e1_neu_seg_stl_det", "e1_stl_det.yaml"),
            ):
                train_cli.main(
                    [
                        "--config", str(EXP_CONFIG_DIR / stl_cfg),
                        "--dry-run", "--dry-run-size", "128",
                        "--device", device_str,
                        "--output-dir", str(out_root / stl_name / "seed_42"),
                        "--override", *common_fast, "train.seed=42", f"experiment.name={stl_name}",
                    ]
                )

            # 2) eval.py with --industrial-c (small subset) and --profile
            eval_cli.main(
                [
                    "--config", str(dc_s42 / "config_resolved.yaml"),
                    "--checkpoint", str(dc_s42 / "best.pth"),
                    "--output-dir", str(dc_s42),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--industrial-c", "--corruptions", "gaussian_noise", "--severities", "1", "3",
                    "--profile",
                ]
            )
            self.assertTrue((dc_s42 / "industrial_c_summary.json").is_file())
            self.assertTrue((dc_s42 / "efficiency_profile.json").is_file())
            with (dc_s42 / "industrial_c_summary.json").open("r", encoding="utf-8") as f:
                ind_c = json.load(f)
            self.assertIn("mRR_composite", ind_c)
            with (dc_s42 / "efficiency_profile.json").open("r", encoding="utf-8") as f:
                prof = json.load(f)
            self.assertGreater(prof["fps"], 0.0)

            # 3) diagnose.py (Stage 1-4 grad curves + CKA + 6-panel + Failure Cases)
            diag_dir = tmp_dir / "diag_out"
            diagnose.main(
                [
                    "--config", str(dc_s42 / "config_resolved.yaml"),
                    "--checkpoint", str(dc_s42 / "best.pth"),
                    "--baseline-config", str(hs_s42 / "config_resolved.yaml"),
                    "--baseline-checkpoint", str(hs_s42 / "best.pth"),
                    "--grad-csv",
                    f"Hard-Sharing={hs_s42 / 'grad_conflicts.csv'}",
                    f"DC-MTNet={dc_s42 / 'grad_conflicts.csv'}",
                    "--output-dir", str(diag_dir),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                ]
            )
            self.assertTrue((diag_dir / "diagnostics_manifest.json").is_file())
            self.assertTrue((diag_dir / "grad_conflict_curves.png").is_file())
            self.assertTrue((diag_dir / "cka" / "cka_matrices.png").is_file())
            self.assertTrue((diag_dir / "failure_cases" / "failure_cases.json").is_file())
            self.assertGreaterEqual(len(list((diag_dir / "six_panel").glob("*.png"))), 1)

            # 4) Cross-domain --init-from (Severstal 4-cls/5-seg/4-det -> NEU-Seg 3-cls/4-seg/3-det)
            sev_dir = tmp_dir / "sev_source"
            train_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e1_severstal_dc_mtnet.yaml"),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--output-dir", str(sev_dir),
                    "--override", *common_fast, "train.seed=42",
                ]
            )
            self.assertTrue((sev_dir / "best.pth").is_file())

            xfer_dir = out_root / "e5_cross_domain_severstal_to_neu_seg" / "seed_42"
            train_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e5_cross_domain_severstal_to_neu_seg.yaml"),
                    "--init-from", str(sev_dir / "best.pth"),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--output-dir", str(xfer_dir),
                    "--override", *common_fast, "train.seed=42",
                ]
            )
            with (xfer_dir / "test_summary.json").open("r", encoding="utf-8") as f:
                xfer_sum = json.load(f)
            self.assertIn("init_from", xfer_sum)
            self.assertGreater(xfer_sum["init_from"]["matched_count"], 100)
            # Final cls linear (4->3), seg classifier (5->4), det cls_pred (4->3) weight+bias => >= 6 mismatched tensors
            self.assertGreaterEqual(xfer_sum["init_from"]["skipped_shape_count"], 6)

            # 5) aggregate_results.py -> JSON, CSV, Markdown, LaTeX + paired stats
            agg_dir = tmp_dir / "summary"
            aggregate_results.main(
                [
                    "--outputs-dir", str(out_root),
                    "--save-dir", str(agg_dir),
                    "--seeds", "42", "3407", "2026",
                ]
            )
            for fname in ("aggregated_summary.json", "aggregated_summary.csv", "paper_table.md", "paper_table.tex"):
                p = agg_dir / fname
                self.assertTrue(p.is_file() and p.stat().st_size > 100, f"Missing/empty summary file: {fname}")

            with (agg_dir / "aggregated_summary.json").open("r", encoding="utf-8") as f:
                agg_data = json.load(f)
            self.assertGreaterEqual(len(agg_data["groups"]), 5)
            hs_group = next(g for g in agg_data["groups"] if g["experiment_name"] == "e1_neu_seg_hard_sharing")
            self.assertEqual(hs_group["num_seeds"], 2)
            self.assertIsNotNone(hs_group["significance_vs_ref"])
            self.assertIn("p_ttest", hs_group["significance_vs_ref"])
            self.assertEqual(hs_group["significance_vs_ref"]["reference_experiment"], "e1_neu_seg_dc_mtnet")

    def test_aggregate_results_exact_delta_m_and_multiseed_latex_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "outputs"
            # Write realistic 3-seed STL + Hard-Sharing + DC-MTNet summaries
            def _write(exp: str, seed: int, tasks: list, model_name: str, adapter: str, rect: str, m: dict) -> None:
                p = out_root / exp / f"seed_{seed}" / "test_summary.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                comp = compute_composite_score(m, tasks)
                payload = {
                    "experiment_name": exp,
                    "dataset": "neu_seg",
                    "model_name": model_name,
                    "backbone": "convnext_tiny",
                    "adapter_type": adapter,
                    "weighting_method": "udw" if rect == "lcgr" else "equal",
                    "rectifier_method": rect,
                    "seed": seed,
                    "tasks": tasks,
                    "det_eval_backend": "pycocotools" if "det" in tasks else None,
                    "best_composite_score": comp,
                    "test_metrics": {**m, "composite_score": comp},
                }
                p.write_text(json.dumps(payload), encoding="utf-8")

            for s, delta in ((42, 0.0), (3407, 0.005), (2026, -0.005)):
                _write("e1_neu_seg_stl_cls", s, ["cls"], "hard_sharing", "none", "none", {"cls": {"macro_f1": 0.80 + delta}})
                _write("e1_neu_seg_stl_seg", s, ["seg"], "hard_sharing", "none", "none", {"seg": {"fg_iou": 0.70 + delta, "mIoU": 0.82}})
                _write("e1_neu_seg_stl_det", s, ["det"], "hard_sharing", "none", "none", {"det": {"mAP50": 0.60 + delta}})
                _write(
                    "e1_neu_seg_hard_sharing",
                    s,
                    ["cls", "seg", "det"],
                    "hard_sharing",
                    "none",
                    "none",
                    {
                        "cls": {"macro_f1": 0.78 + delta},
                        "seg": {"fg_iou": 0.68 + delta, "mIoU": 0.80},
                        "det": {"mAP50": 0.57 + delta},
                    },
                )
                _write(
                    "e1_neu_seg_dc_mtnet",
                    s,
                    ["cls", "seg", "det"],
                    "dc_mtnet",
                    "foda",
                    "lcgr",
                    {
                        "cls": {"macro_f1": 0.88 + delta * 1.2},
                        "seg": {"fg_iou": 0.77 + delta * 1.2, "mIoU": 0.87},
                        "det": {"mAP50": 0.66 + delta * 1.2},
                    },
                )

            agg = aggregate_results.aggregate_outputs(
                outputs_dir=out_root, save_dir=Path(tmp) / "summary", seeds_filter=[42, 3407, 2026]
            )
            dc_g = next(g for g in agg["groups"] if g["experiment_name"] == "e1_neu_seg_dc_mtnet")
            hs_g = next(g for g in agg["groups"] if g["experiment_name"] == "e1_neu_seg_hard_sharing")

            # DC-MTNet improves every task by exactly +10% over same-backbone STL => Delta_m == +10.0%
            self.assertAlmostEqual(dc_g["delta_m_pct"], 10.0, places=3)
            self.assertLess(hs_g["delta_m_pct"], 0.0)
            self.assertLess(hs_g["significance_vs_ref"]["p_ttest"], 0.01)

            tex = Path(agg["tex_path"]).read_text(encoding="utf-8")
            md = Path(agg["md_path"]).read_text(encoding="utf-8")
            self.assertIn("+10.00", tex)
            self.assertIn("+10.00%", md)


class TestFeaturizeScriptsIntegrity(unittest.TestCase):
    def test_featurize_scripts_exist_use_unix_lf_and_valid_paths(self) -> None:
        expected = [
            "setup_env.sh",
            "prepare_data.sh",
            "run_wave1_validate.sh",
            "run_wave2_full.sh",
        ]
        for name in expected:
            p = FEATURIZE_DIR / name
            self.assertTrue(p.is_file(), f"Missing Featurize script: {name}")
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in Linux bash script {name}!")
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"), f"Invalid shebang in {name}")

        wave2_txt = (FEATURIZE_DIR / "run_wave2_full.sh").read_text(encoding="utf-8")
        for token in (
            "--no-overwrite-summary",
            "config_resolved.yaml",
            "--init-from)",
            "train.batch_size=2",
            "e1_neu_seg_${bb_tag}_stl_cls",
            "e1_pku_pcb_stl_cls",
            "e1_pku_pcb_stl_det",
            "e1_pku_pcb_hard_sharing",
        ):
            self.assertIn(token, wave2_txt, f"Expected Phase 4.1 hotfix token missing in run_wave2_full.sh: {token}")


class TestPhase41HotfixRegressions(unittest.TestCase):
    def tearDown(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_eval_industrial_c_preserves_existing_seed3407_summary(self) -> None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "e1_neu_seg_hard_sharing" / "seed_3407"
            run_dir.mkdir(parents=True, exist_ok=True)
            orig_summary = {
                "experiment_name": "e1_neu_seg_hard_sharing",
                "dataset": "neu_seg",
                "seed": 3407,
                "best_epoch": 17,
                "best_composite_score": 0.7777,
                "tasks": ["cls", "seg", "det"],
            }
            summary_path = run_dir / "test_summary.json"
            summary_path.write_text(json.dumps(orig_summary, indent=2), encoding="utf-8")

            # Deliberately pass YAML with default seed=42 and different experiment.name
            eval_cli.main(
                [
                    "--config", str(EXP_CONFIG_DIR / "e1_mtl_hard_sharing.yaml"),
                    "--output-dir", str(run_dir),
                    "--dry-run", "--dry-run-size", "128",
                    "--device", device_str,
                    "--override", "model.backbone=mobilenet_v3_large", "model.heads.cls.hidden_dim=64",
                    "model.heads.seg.fpn_dim=64", "model.heads.det.fpn_dim=64",
                    "--industrial-c", "--corruptions", "gaussian_noise", "--severities", "1",
                ]
            )

            self.assertTrue((run_dir / "industrial_c_summary.json").is_file())
            after = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(after["seed"], 3407)
            self.assertEqual(after["experiment_name"], "e1_neu_seg_hard_sharing")
            self.assertEqual(after["best_epoch"], 17)
            self.assertAlmostEqual(after["best_composite_score"], 0.7777, places=6)

    def test_export_failure_cases_sanitizes_slash_sample_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "failures"
            dummy_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
            records = [
                {
                    "sample_id": "MT_Blowhole/img_01",
                    "image_rel_path": "MT_Blowhole/Imgs/img_01.jpg",
                    "sample_fg_dice": 0.12,
                    "missed_gt_boxes": 2,
                    "num_gt_boxes": 2,
                    "num_pred_boxes": 0,
                    "image_rgb": dummy_rgb,
                    "gt_mask": np.zeros((64, 64), dtype=np.int64),
                    "pred_mask": np.zeros((64, 64), dtype=np.int64),
                    "gt_boxes": np.zeros((0, 4), dtype=np.float32),
                    "pred_boxes": np.zeros((0, 4), dtype=np.float32),
                    "pred_scores": np.zeros((0,), dtype=np.float32),
                }
            ]
            res = DiagnosticsEngine.export_failure_cases(records, save_dir=out_dir, top_k=5)
            self.assertEqual(res["count"], 1)
            self.assertEqual(len(res["saved_images"]), 1)
            img_p = Path(res["saved_images"][0])
            self.assertTrue(img_p.is_file())
            self.assertEqual(img_p.parent.resolve(), out_dir.resolve())
            self.assertNotIn("/", img_p.name)
            meta = json.loads(Path(res["json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(meta[0]["sample_id"], "MT_Blowhole/img_01")

    def test_cross_stitch_state_dict_has_no_duplicate_backbone_keys(self) -> None:
        model = CrossStitchNet(
            backbone_name="mobilenet_v3_large",
            pretrained=False,
            tasks=["cls", "seg", "det"],
            cls_hidden_dim=32,
            seg_fpn_dim=32,
            det_fpn_dim=32,
        )
        sd_keys = list(model.state_dict().keys())
        dup_keys = [k for k in sd_keys if k.startswith("backbone.")]
        self.assertEqual(dup_keys, [], f"Found duplicate backbone.* keys in CrossStitchNet.state_dict(): {dup_keys[:5]}")
        self.assertIs(model.backbone, model.backbones["cls"])
        self.assertTrue(any(k.startswith("backbones.cls.") for k in sd_keys))
        self.assertTrue(any(k.startswith("backbones.seg.") for k in sd_keys))
        self.assertTrue(any(k.startswith("backbones.det.") for k in sd_keys))

    def test_gradnorm_step1_auto_init_and_amp_scaler_support(self) -> None:
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        model = DCMTNet(
            backbone_name="mobilenet_v3_large",
            pretrained=False,
            tasks=["cls", "seg"],
            adapter_rank=8,
            cls_hidden_dim=32,
            seg_fpn_dim=32,
        ).to(device)
        gn = GradNormWeighter(tasks=["cls", "seg"]).to(device)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_cuda)

        x = torch.randn(1, 3, 128, 128, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            out = model(x)
            raw_l = {"cls": out["cls"].float().pow(2).mean(), "seg": out["seg"].float().pow(2).mean()}

        # Must auto-initialize init_losses directly inside update_weights on Step 1
        self.assertIsNone(gn.init_losses)
        stage4_params = model.get_backbone_stage_params()["stage4"]
        gn.update_weights(raw_l, stage4_params, scaler=scaler)
        self.assertIsNotNone(gn.init_losses)
        self.assertAlmostEqual(float(gn.task_weights.sum().item()), 2.0, places=4)
        self.assertTrue(torch.isfinite(gn.task_weights).all())

        # Main AMP backward must still succeed cleanly after update_weights
        weighted, _ = gn.compute_weighted_losses(raw_l)
        scaler.scale(weighted["cls"] + weighted["seg"]).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_verify_cloud_data_supports_inner_prefix_wrapper_dir(self) -> None:
        from scripts.verify_cloud_data import verify_split_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split_json = root / "neu_seg_mock.json"
            payload = {
                "meta": {
                    "dataset_name": "neu_seg",
                    "inner_prefix": "NEU_Seg-main/",
                    "has_mask": True,
                },
                "splits": {
                    "train": [
                        {
                            "sample_id": "train_001",
                            "image_rel_path": "images/training/001.jpg",
                            "mask_rel_path": "annotations/training/001.png",
                        }
                    ],
                    "val": [
                        {
                            "sample_id": "val_002",
                            "image_rel_path": "images/training/002.jpg",
                            "mask_rel_path": "annotations/training/002.png",
                        }
                    ],
                    "test": [
                        {
                            "sample_id": "test_003",
                            "image_rel_path": "images/test/003.jpg",
                            "mask_rel_path": "annotations/test/003.png",
                        }
                    ],
                },
            }
            split_json.write_text(json.dumps(payload), encoding="utf-8")

            # Case 1: Unzipped with outer wrapper folder matching meta['inner_prefix']
            ds_wrapped = root / "NEU-Seg"
            for sp_recs in payload["splits"].values():
                for rec in sp_recs:
                    for rel in (rec["image_rel_path"], rec["mask_rel_path"]):
                        fp = ds_wrapped / "NEU_Seg-main" / Path(rel)
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_bytes(b"mock")
            ok_wrap, msg_wrap = verify_split_dir(split_json, ds_wrapped, ds_key="neu_seg")
            self.assertTrue(ok_wrap, f"Expected inner_prefix wrapper dir to pass: {msg_wrap}")

            # Case 2: Missing one mask inside inner_prefix must fail cleanly
            (ds_wrapped / "NEU_Seg-main" / "annotations" / "test" / "003.png").unlink()
            ok_miss, msg_miss = verify_split_dir(split_json, ds_wrapped, ds_key="neu_seg")
            self.assertFalse(ok_miss, f"Expected missing mask to fail: {msg_miss}")

            # Case 3: Direct layout without outer wrapper folder also passes
            ds_direct = root / "NEU-Seg-direct"
            for sp_recs in payload["splits"].values():
                for rec in sp_recs:
                    for rel in (rec["image_rel_path"], rec["mask_rel_path"]):
                        fp = ds_direct / Path(rel)
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_bytes(b"mock")
            ok_dir, msg_dir = verify_split_dir(split_json, ds_direct, ds_key="neu_seg")
            self.assertTrue(ok_dir, f"Expected direct unpacked dir to pass: {msg_dir}")


if __name__ == "__main__":
    unittest.main()
