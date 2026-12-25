# -*- coding: utf-8 -*-
"""Phase 2 unit tests: Haar DWT/IDWT, 4 backbones param coverage, FODA/L_orth, 3 heads, CUDA AMP Dry-Run."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Tuple
import unittest

import torch

from models.adapters.haar_dwt import HaarDWT2D, HaarIDWT2D
from models.backbones.base import STAGE_NAMES
from models.backbones.registry import BACKBONE_REGISTRY, build_backbone
from models.heads.fcos_head import FCOSLiteHead
from models.mtl_net import DCMTNet, build_model
from utils.config import deep_merge, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_CONFIGS: Dict[str, Path] = {
    "convnext_tiny": REPO_ROOT / "configs" / "models" / "dc_mtnet_convnext.yaml",
    "swin_tiny": REPO_ROOT / "configs" / "models" / "dc_mtnet_swin.yaml",
    "resnet34": REPO_ROOT / "configs" / "models" / "dc_mtnet_resnet34.yaml",
    "mobilenet_v3_large": REPO_ROOT / "configs" / "models" / "dc_mtnet_mobilenet.yaml",
}

TARGET_RESOLUTIONS: List[Tuple[int, int]] = [
    (256, 256),    # NEU-Seg / Magnetic-Tile
    (512, 256),    # KolektorSDD2 portrait
    (256, 1024),   # Severstal Steel wide strip
]

ALL_TASK_SUBSETS: List[List[str]] = [
    ["cls"],
    ["seg"],
    ["det"],
    ["cls", "seg"],
    ["cls", "det"],
    ["seg", "det"],
    ["cls", "seg", "det"],
]


def _compute_dummy_composite_loss(
    outputs: Dict[str, object],
    tasks: List[str],
    orth_weight: float = 0.05,
) -> torch.Tensor:
    """Create a realistic differentiable composite loss over all active outputs + L_orth."""
    loss = outputs["l_orth"] * orth_weight
    if "cls" in tasks:
        cls_logits = outputs["cls"]
        target_cls = torch.zeros(cls_logits.shape[0], dtype=torch.long, device=cls_logits.device)
        loss = loss + torch.nn.functional.cross_entropy(cls_logits, target_cls)
    if "seg" in tasks:
        seg_logits = outputs["seg"]
        b, _, h, w = seg_logits.shape
        target_seg = torch.zeros((b, h, w), dtype=torch.long, device=seg_logits.device)
        loss = loss + torch.nn.functional.cross_entropy(seg_logits, target_seg)
    if "det" in tasks:
        det_out = outputs["det"]
        det_loss = sum(
            torch.nn.functional.binary_cross_entropy_with_logits(t, torch.zeros_like(t))
            for t in det_out["cls_logits"]
        )
        det_loss = det_loss + sum(
            torch.nn.functional.binary_cross_entropy_with_logits(t, torch.zeros_like(t))
            for t in det_out["ctr_logits"]
        )
        det_loss = det_loss + sum(
            torch.nn.functional.smooth_l1_loss(t, torch.full_like(t, 8.0))
            for t in det_out["reg_preds"]
        ) * 0.01
        loss = loss + det_loss
    return loss


class TestHaarWavelet(unittest.TestCase):
    def test_parameter_free_perfect_reconstruction_and_grad(self) -> None:
        dwt = HaarDWT2D()
        idwt = HaarIDWT2D()
        self.assertEqual(sum(p.numel() for p in dwt.parameters()), 0)
        self.assertEqual(sum(p.numel() for p in idwt.parameters()), 0)

        torch.manual_seed(42)
        for shape in [(2, 16, 64, 64), (1, 8, 32, 128), (2, 8, 33, 47), (1, 4, 1, 5)]:
            x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
            ll, lh, hl, hh, target_hw = dwt(x)
            self.assertEqual(target_hw, (shape[2], shape[3]))
            rec = idwt(ll, lh, hl, hh, target_hw=target_hw)
            self.assertEqual(tuple(rec.shape), shape)
            max_err = float((x - rec).abs().max().item())
            self.assertLess(max_err, 1e-5, f"Haar reconstruction err too high for shape {shape}: {max_err}")

            # Verify gradient flow through high-frequency subbands
            hf_only = idwt(torch.zeros_like(ll), lh, hl, hh, target_hw=target_hw)
            hf_only.pow(2).mean().backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(float(x.grad.abs().sum().item()), 0.0)


class TestBackboneCoverageAndShapes(unittest.TestCase):
    def test_all_4_backbones_strict_stage_param_coverage_and_shapes(self) -> None:
        self.assertEqual(
            set(BACKBONE_REGISTRY.keys()),
            {"convnext_tiny", "swin_tiny", "resnet34", "mobilenet_v3_large"},
        )
        for bb_name in BACKBONE_REGISTRY:
            bb = build_backbone(bb_name, pretrained=False)
            bb.eval()

            # 100% coverage & zero overlap assertion across stage1..stage4
            stage_counts = bb.verify_stage_param_coverage()
            self.assertEqual(tuple(stage_counts.keys()), STAGE_NAMES)
            for st in STAGE_NAMES:
                self.assertGreater(stage_counts[st], 0, f"{bb_name}.{st} has 0 params")

            groups = bb.get_stage_param_groups(trainable_only=True)
            group_ids = [id(p) for st in STAGE_NAMES for p in groups[st]]
            all_trainable_ids = [id(p) for p in bb.parameters() if p.requires_grad]
            self.assertEqual(len(group_ids), len(set(group_ids)), f"Overlap detected in {bb_name}")
            self.assertEqual(set(group_ids), set(all_trainable_ids), f"Incomplete coverage in {bb_name}")

            # Verify exact multi-scale NCHW output pyramid shapes on all 3 target resolutions
            with torch.no_grad():
                for h, w in TARGET_RESOLUTIONS:
                    x = torch.randn(1, 3, h, w)
                    feats = bb(x)
                    self.assertEqual(len(feats), 4)
                    for idx, (f, c_exp, s_exp) in enumerate(zip(feats, bb.out_channels, bb.strides)):
                        expected_shape = (1, c_exp, h // s_exp, w // s_exp)
                        self.assertEqual(
                            tuple(f.shape),
                            expected_shape,
                            f"{bb_name} stage{idx + 1} shape mismatch for {(h, w)}",
                        )


class TestFODAOrthLossAndParamBudget(unittest.TestCase):
    def test_single_task_and_hard_sharing_orth_zero_and_graph_safe(self) -> None:
        x = torch.randn(1, 3, 128, 128)
        # Single-task modes
        for t in ("cls", "seg", "det"):
            model = DCMTNet(
                backbone_name="resnet34",
                pretrained=False,
                tasks=[t],
                adapter_type="foda",
                adapter_rank=16,
            )
            out = model(x)
            l_orth = out["l_orth"]
            self.assertEqual(l_orth.ndim, 0)
            self.assertEqual(l_orth.device, x.device)
            self.assertEqual(float(l_orth.item()), 0.0)
            loss = _compute_dummy_composite_loss(out, [t], orth_weight=0.05)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

        # Hard-Sharing mode (adapter_type="none")
        hs_model = DCMTNet(
            backbone_name="resnet34",
            pretrained=False,
            tasks=["cls", "seg", "det"],
            adapter_type="none",
        )
        stats = hs_model.get_adapter_param_stats()
        self.assertEqual(stats["adapter_params"], 0)
        out = hs_model(x)
        self.assertEqual(float(out["l_orth"].item()), 0.0)
        loss = _compute_dummy_composite_loss(out, ["cls", "seg", "det"], orth_weight=0.05)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_multitask_orth_loss_strictly_zero_backbone_grad(self) -> None:
        torch.manual_seed(7)
        model = DCMTNet(
            backbone_name="convnext_tiny",
            pretrained=False,
            tasks=["cls", "seg", "det"],
            adapter_type="foda",
            adapter_rank=32,
            use_gcti=True,
        )
        x = torch.randn(1, 3, 128, 128)
        out = model(x)
        l_orth = out["l_orth"]

        self.assertTrue(l_orth.requires_grad)
        self.assertGreater(float(l_orth.item()), 0.0)
        self.assertLessEqual(float(l_orth.item()), 1.0)

        model.zero_grad(set_to_none=True)
        l_orth.backward()

        # 1) ZERO shared backbone gradient pollution
        for name, p in model.backbone.named_parameters():
            self.assertIsNone(
                p.grad,
                f"Backbone parameter '{name}' received non-None gradient from L_orth!",
            )

        # 2) All heads must also have None grad
        for name, p in model.heads.named_parameters():
            self.assertIsNone(p.grad, f"Head parameter '{name}' received non-None gradient from L_orth!")

        # 3) Strictly W_up adapter weights must receive finite non-zero gradients; other adapter params stay None
        up_proj_ids = set()
        for stage_mod in model.adapter_bank.stage_adapters:
            for t in model.tasks:
                w_up = stage_mod[t].up_proj.weight
                up_proj_ids.add(id(w_up))
                self.assertIsNotNone(w_up.grad, f"W_up for task '{t}' missing gradient from L_orth")
                self.assertTrue(torch.isfinite(w_up.grad).all())
                self.assertGreater(float(w_up.grad.abs().sum().item()), 0.0)

        for name, p in model.adapter_bank.named_parameters():
            if id(p) not in up_proj_ids:
                self.assertIsNone(
                    p.grad,
                    f"Non-W_up adapter param '{name}' unexpectedly received gradient from L_orth",
                )

    def test_full_model_parameter_partition_complete_and_disjoint(self) -> None:
        for bb_name, cfg_path in MODEL_CONFIGS.items():
            cfg = load_config(cfg_path)
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)

            bb_groups = model.get_backbone_stage_params(trainable_only=True)
            bb_ids = [id(p) for st in STAGE_NAMES for p in bb_groups[st]]
            task_ids = [id(p) for t in model.tasks for p in model.get_task_specific_params(t)]

            combined = bb_ids + task_ids
            all_ids = [id(p) for p in model.parameters() if p.requires_grad]
            self.assertEqual(len(combined), len(set(combined)), f"Param overlap in {bb_name} DCMTNet")
            self.assertEqual(set(combined), set(all_ids), f"Missing params in {bb_name} DCMTNet partition")

            # Strict FODA parameter budget check (< 5% of backbone parameters)
            stats = model.get_adapter_param_stats()
            self.assertLess(
                stats["adapter_ratio_pct"],
                5.0,
                f"{bb_name} FODA adapter ratio {stats['adapter_ratio_pct']:.2f}% exceeds 5% budget",
            )

    def test_foda_ablation_switches(self) -> None:
        x = torch.randn(1, 3, 128, 128)
        combos = [
            (True, True, True),
            (True, False, True),
            (False, True, True),
            (False, False, False),
        ]
        for use_haar, use_strip, use_gcti in combos:
            model = DCMTNet(
                backbone_name="resnet34",
                pretrained=False,
                tasks=["cls", "seg", "det"],
                adapter_rank=16,
                use_haar=use_haar,
                use_strip=use_strip,
                use_gcti=use_gcti,
            )
            out = model(x, return_diagnostics=True)
            self.assertEqual(tuple(out["cls"].shape), (1, 3))
            self.assertEqual(tuple(out["seg"].shape), (1, 4, 128, 128))
            self.assertEqual(len(out["det"]["cls_logits"]), 4)
            if use_haar:
                self.assertIsNotNone(out["diagnostics"]["haar_high_freq"]["seg"][0])
            else:
                self.assertIsNone(out["diagnostics"]["haar_high_freq"]["seg"][0])


class TestHeadsAndFairnessBoundary(unittest.TestCase):
    def test_pku_pcb_disables_mask_guided_assign_and_blocks_seg(self) -> None:
        ds_cfg = load_config(REPO_ROOT / "configs" / "datasets" / "pku_pcb.yaml")
        m_cfg = load_config(MODEL_CONFIGS["convnext_tiny"])
        cfg = deep_merge(ds_cfg, m_cfg)
        cfg["model"]["pretrained"] = False
        cfg["model"]["heads"]["det"]["use_mask_guided_assign"] = True

        # Enabling seg on has_mask=False dataset must raise ValueError
        with self.assertRaises(ValueError):
            build_model(cfg)

        # Switching to [cls, det] succeeds and auto-disables mask-guided assignment
        cfg["model"]["tasks"] = ["cls", "det"]
        model = build_model(cfg)
        self.assertFalse(model.has_mask)
        self.assertFalse(model.effective_mask_guided_assign)
        self.assertFalse(model.heads["det"].use_mask_guided_assign)
        self.assertEqual(model.heads["cls"].num_classes, 6)
        self.assertEqual(model.heads["det"].num_classes, 6)

    def test_fcos_assign_targets_center_sampling_vs_mask_guided_and_decode(self) -> None:
        head = FCOSLiteHead(in_channels=[64, 128, 256, 512], num_classes=3, use_mask_guided_assign=False)
        level_shapes = [(64, 64), (32, 32), (16, 16), (8, 8)]  # 256x256 input
        locs = head.compute_locations(level_shapes, device=torch.device("cpu"))

        # Create a slender diagonal scratch from (20, 20) to (140, 140) -> box bg ratio >> 70%
        mask = torch.zeros((1, 256, 256), dtype=torch.long)
        for p in range(20, 141):
            mask[0, p - 1 : p + 2, p - 1 : p + 2] = 1
        gt_boxes = [torch.tensor([[19.0, 19.0, 142.0, 142.0]], dtype=torch.float32)]
        gt_labels = [torch.tensor([0], dtype=torch.long)]

        # Standard Center-Sampling (E1 default)
        t_std = head.assign_targets(locs, gt_boxes, gt_labels, gt_masks=mask, use_mask_guided=False)
        self.assertGreater(int(t_std["pos_mask"].sum().item()), 0)
        pos_ctr = t_std["ctr_targets"][t_std["pos_mask"]]
        self.assertTrue(((pos_ctr >= 0.0) & (pos_ctr <= 1.0 + 1e-5)).all())

        # Mask-Guided Assignment (E2 ablation)
        t_mg = head.assign_targets(locs, gt_boxes, gt_labels, gt_masks=mask, use_mask_guided=True)
        self.assertGreater(int(t_mg["pos_mask"].sum().item()), 0)
        # Mask-guided positives on a slender diagonal scratch differ from pure center-box sampling
        self.assertFalse(torch.equal(t_std["pos_mask"], t_mg["pos_mask"]))

        # Verify decode_predictions output structure & bounds
        dummy_feats = [
            torch.randn(1, c, h, w) for c, (h, w) in zip([64, 128, 256, 512], level_shapes)
        ]
        det_out = head(dummy_feats)
        decoded = head.decode_predictions(det_out, img_hw=(256, 256), conf_thresh=0.05, max_det=50)
        self.assertEqual(len(decoded), 1)
        boxes = decoded[0]["boxes"]
        scores = decoded[0]["scores"]
        labels = decoded[0]["labels"]
        self.assertLessEqual(boxes.shape[0], 50)
        self.assertEqual(boxes.shape[0], scores.shape[0])
        self.assertEqual(boxes.shape[0], labels.shape[0])
        if boxes.shape[0] > 0:
            self.assertTrue((boxes[:, 2] > boxes[:, 0]).all())
            self.assertTrue((boxes[:, 3] > boxes[:, 1]).all())
            self.assertTrue((boxes[:, [0, 2]] >= 0.0).all() and (boxes[:, [0, 2]] <= 256.0).all())
            self.assertTrue((boxes[:, [1, 3]] >= 0.0).all() and (boxes[:, [1, 3]] <= 256.0).all())


class TestLocalCudaAmpDryRun(unittest.TestCase):
    def setUp(self) -> None:
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")

    def tearDown(self) -> None:
        gc.collect()
        if self.use_cuda:
            torch.cuda.empty_cache()

    def _run_one_amp_step(
        self,
        model: DCMTNet,
        resolution: Tuple[int, int],
        return_diagnostics: bool = False,
    ) -> Dict[str, object]:
        model.to(self.device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        # Use init_scale=1024 (PyTorch default 65536 exceeds FP16 max 65504 when true grad >= 1.0)
        init_scale = 1024.0
        scaler = torch.amp.GradScaler("cuda", init_scale=init_scale, enabled=self.use_cuda)

        h, w = resolution
        x = torch.randn(1, 3, h, w, device=self.device)
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_cuda):
            outputs = model(x, return_diagnostics=return_diagnostics)
            loss = _compute_dummy_composite_loss(outputs, model.tasks, orth_weight=0.05)

        self.assertTrue(torch.isfinite(loss), f"Non-finite loss on {model.backbone.backbone_name} {resolution}")
        if "cls" in model.tasks:
            self.assertEqual(tuple(outputs["cls"].shape), (1, 3))
            self.assertTrue(torch.isfinite(outputs["cls"]).all())
        if "seg" in model.tasks:
            self.assertEqual(tuple(outputs["seg"].shape), (1, 4, h, w))
            self.assertTrue(torch.isfinite(outputs["seg"]).all())
        if "det" in model.tasks:
            for lvl, (cl, rg, ct, st) in enumerate(
                zip(
                    outputs["det"]["cls_logits"],
                    outputs["det"]["reg_preds"],
                    outputs["det"]["ctr_logits"],
                    model.backbone.strides,
                )
            ):
                self.assertEqual(tuple(cl.shape), (1, 3, h // st, w // st))
                self.assertEqual(tuple(rg.shape), (1, 4, h // st, w // st))
                self.assertEqual(tuple(ct.shape), (1, 1, h // st, w // st))
                self.assertTrue(torch.isfinite(cl).all())
                self.assertTrue(torch.isfinite(rg).all() and (rg > 0).all())
                self.assertTrue(torch.isfinite(ct).all())

        scaler.scale(loss).backward()
        scaler.unscale_(opt)

        grad_count = 0
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                grad_count += 1
                self.assertTrue(
                    torch.isfinite(p.grad).all(),
                    f"Non-finite grad in '{name}' on {model.backbone.backbone_name} {resolution}",
                )
        self.assertGreater(grad_count, 0)

        scaler.step(opt)
        scaler.update()
        if self.use_cuda:
            self.assertEqual(
                scaler.get_scale(),
                init_scale,
                f"GradScaler encountered Inf/NaN overflow and backed off on {model.backbone.backbone_name} {resolution}",
            )
        return outputs

    def test_4_backbones_x_3_resolutions_amp_dry_run(self) -> None:
        for bb_name, cfg_path in MODEL_CONFIGS.items():
            cfg = load_config(cfg_path)
            cfg["model"]["pretrained"] = False
            model = build_model(cfg)
            stats = model.get_adapter_param_stats()
            self.assertLess(stats["adapter_ratio_pct"], 5.0)

            for res in TARGET_RESOLUTIONS:
                self._run_one_amp_step(model, res, return_diagnostics=False)

            del model
            gc.collect()
            if self.use_cuda:
                torch.cuda.empty_cache()

    def test_all_7_task_subsets_amp_dry_run_and_diagnostics(self) -> None:
        for subset in ALL_TASK_SUBSETS:
            model = DCMTNet(
                backbone_name="convnext_tiny",
                pretrained=False,
                tasks=subset,
                adapter_type="foda",
                adapter_rank=32,
                use_gcti=True,
            )
            outputs = self._run_one_amp_step(model, (256, 256), return_diagnostics=True)

            expected_keys = set(subset) | {"l_orth", "diagnostics"}
            self.assertEqual(set(outputs.keys()), expected_keys)
            if len(subset) == 1:
                self.assertEqual(float(outputs["l_orth"].item()), 0.0)
                self.assertEqual(outputs["diagnostics"]["gcti_alphas"], [])
            else:
                self.assertGreater(float(outputs["l_orth"].item()), 0.0)
                self.assertEqual(len(outputs["diagnostics"]["gcti_alphas"]), 4)

            self.assertEqual(set(outputs["diagnostics"]["decoupled_low_rank"].keys()), set(subset))

            del model
            gc.collect()
            if self.use_cuda:
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
