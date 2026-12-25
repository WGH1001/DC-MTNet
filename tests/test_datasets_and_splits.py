# -*- coding: utf-8 -*-
"""Unit and read-only real-ZIP integration tests for parsers, splitters, and unified DataLoader."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.corruptions import build_corruption_fn
from data.datasets import IndustrialMultiTaskDataset, SyntheticMultiTaskDataset, multitask_collate_fn
from data.parsers import (
    make_fewshot_train_subset,
    open_file_source,
    parse_kolektor_sdd2,
    parse_magnetic_tile,
    parse_neu_seg,
    parse_pku_pcb,
    parse_severstal,
    verify_split_integrity,
)

ZIP_ROOT = Path(r"E:\1awgh")


class TestSyntheticDatasetAndCollate(unittest.TestCase):
    def test_synthetic_modes_and_resolutions(self) -> None:
        cases = [
            ("multilabel", 3, 4, 3, True, (256, 256)),
            ("binary", 1, 1, 1, True, (512, 256)),
            ("multiclass_with_normal", 6, 6, 5, True, (256, 256)),
            ("multilabel", 4, 5, 4, True, (256, 1024)),
            ("multiclass", 6, 0, 6, False, (512, 768)),
        ]
        for cls_mode, n_cls, n_seg, n_det, has_mask, hw in cases:
            ds = SyntheticMultiTaskDataset(
                num_samples=4,
                input_size=hw,
                cls_mode=cls_mode,
                num_cls_classes=n_cls,
                num_seg_classes=n_seg,
                num_det_classes=n_det,
                has_mask=has_mask,
                seed=42,
            )
            loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
            batch = next(iter(loader))
            self.assertEqual(tuple(batch["images"].shape), (2, 3, hw[0], hw[1]))
            self.assertEqual(len(batch["det_boxes"]), 2)
            self.assertEqual(len(batch["det_labels"]), 2)
            if has_mask:
                self.assertEqual(tuple(batch["seg_masks"].shape), (2, hw[0], hw[1]))
            else:
                self.assertIsNone(batch["seg_masks"])


class TestRealZipParsersReadOnly(unittest.TestCase):
    """Read-only verification against real ZIP archives in E:\\1awgh (skipped if absent)."""

    def _skip_if_missing(self, filename: str) -> Path:
        p = ZIP_ROOT / filename
        if not p.is_file():
            self.skipTest(f"Real archive not present at {p}")
        return p

    def test_neu_seg_parser_and_dataloader(self) -> None:
        zp = self._skip_if_missing("NEU-Seg.zip")
        with open_file_source(zp) as src:
            p1 = parse_neu_seg(src, seed=42)
            p2 = parse_neu_seg(src, seed=42)
        self.assertEqual(p1["meta"]["split_sha256"], p2["meta"]["split_sha256"])
        self.assertEqual(p1["meta"]["counts"]["test"], 840)
        self.assertEqual(p1["meta"]["counts"]["train"] + p1["meta"]["counts"]["val"], 3630)
        self.assertTrue(all("README" not in r["image_rel_path"] for s in p1["splits"].values() for r in s))

        # Few-shot 10% subset check
        fs10 = make_fewshot_train_subset(p1, ratio=0.10, seed=42)
        self.assertAlmostEqual(fs10["meta"]["counts"]["train"], int(p1["meta"]["counts"]["train"] * 0.10), delta=2)

        # Load real 2-sample batch with Industrial-C corruption hook directly read-only from ZIP
        with tempfile.TemporaryDirectory() as td:
            sp_json = Path(td) / "neu_seg.json"
            sp_json.write_text(json.dumps(p1), encoding="utf-8")
            ds = IndustrialMultiTaskDataset(
                split_json=sp_json,
                data_root=zp,
                split="test",
                input_size=(256, 256),
                corruption_fn=build_corruption_fn("gaussian_noise", severity=3, base_seed=42),
            )
            sample = ds[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 256, 256))
            self.assertEqual(tuple(sample["seg_mask"].shape), (256, 256))
            self.assertEqual(tuple(sample["cls_target"].shape), (3,))
            self.assertEqual(sample["det_boxes"].ndim, 2)

    def test_magnetic_tile_whitelist_and_threshold(self) -> None:
        zp = self._skip_if_missing("Magnetic-Tile.zip")
        with open_file_source(zp) as src:
            payload = parse_magnetic_tile(src, seed=42)
        verify_split_integrity(payload)
        total = sum(payload["meta"]["counts"].values())
        # 1344 raw pairs - 4 empty MT_Uneven masks = 1340 clean pairs
        self.assertEqual(total, 1340)
        self.assertEqual(len(payload["meta"]["dropped_empty_defect_samples"]), 4)
        for recs in payload["splits"].values():
            for r in recs:
                self.assertIn("/Imgs/", r["image_rel_path"])
                self.assertNotIn("dataset.jpg", r["image_rel_path"])

    def test_kolektor_sdd2_copy_filtering_and_portrait_loading(self) -> None:
        zp = self._skip_if_missing("KolektorSDD2.zip")
        with open_file_source(zp) as src:
            payload = parse_kolektor_sdd2(src, seed=42)
        verify_split_integrity(payload)
        self.assertEqual(payload["meta"]["counts"]["test"], 1004)
        self.assertEqual(payload["meta"]["counts"]["train"] + payload["meta"]["counts"]["val"], 2331)
        ignored = payload["meta"]["ignored_non_canonical_files"]
        self.assertTrue(any("(copy)" in x for x in ignored))

        with tempfile.TemporaryDirectory() as td:
            sp_json = Path(td) / "ksdd2.json"
            sp_json.write_text(json.dumps(payload), encoding="utf-8")
            ds = IndustrialMultiTaskDataset(
                split_json=sp_json,
                data_root=zp,
                split="test",
                input_size=(512, 256),  # portrait H=512, W=256
            )
            sample = ds[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 512, 256))
            self.assertEqual(tuple(sample["seg_mask"].shape), (512, 256))
            self.assertEqual(tuple(sample["cls_target"].shape), (1,))

    def test_pku_pcb_board_disjoint_and_whitelist(self) -> None:
        zp = self._skip_if_missing("PKU-Market-PCB.zip")
        with open_file_source(zp) as src:
            payload = parse_pku_pcb(src, seed=42)
        verify_split_integrity(payload)
        total = sum(payload["meta"]["counts"].values())
        self.assertEqual(total, 693)
        self.assertFalse(payload["meta"]["has_mask"])
        boards = payload["meta"]["boards"]
        self.assertEqual(len(boards["train"]), 6)
        self.assertEqual(len(boards["val"]), 2)
        self.assertEqual(len(boards["test"]), 2)
        for recs in payload["splits"].values():
            for r in recs:
                self.assertNotIn("rotation", r["image_rel_path"].lower())
                self.assertNotIn("pcb_used", r["image_rel_path"].lower())
                self.assertGreater(len(r["boxes"]), 0)

        with tempfile.TemporaryDirectory() as td:
            sp_json = Path(td) / "pku.json"
            sp_json.write_text(json.dumps(payload), encoding="utf-8")
            ds = IndustrialMultiTaskDataset(
                split_json=sp_json,
                data_root=zp,
                split="test",
                input_size=(512, 768),
                tasks=("cls", "det"),
            )
            loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=multitask_collate_fn)
            batch = next(iter(loader))
            self.assertEqual(tuple(batch["images"].shape), (2, 3, 512, 768))
            self.assertIsNone(batch["seg_masks"])
            self.assertEqual(batch["cls_targets"].dtype, torch.long)

    def test_severstal_all_12568_images_and_rle_loading(self) -> None:
        zp = self._skip_if_missing("severstal-steel-defect-detection.zip")
        with open_file_source(zp) as src:
            payload = parse_severstal(src, seed=42)
        verify_split_integrity(payload)
        self.assertEqual(sum(payload["meta"]["counts"].values()), 12568)
        self.assertEqual(payload["meta"]["defect_free_images"], 5902)
        self.assertEqual(payload["meta"]["defect_images"], 6666)

        # Load a real defect sample + a real defect-free sample via IndustrialMultiTaskDataset
        with tempfile.TemporaryDirectory() as td:
            sp_json = Path(td) / "severstal.json"
            sp_json.write_text(json.dumps(payload), encoding="utf-8")
            ds = IndustrialMultiTaskDataset(
                split_json=sp_json,
                data_root=zp,
                split="val",
                input_size=(256, 1024),
            )
            defect_idx = next(i for i, r in enumerate(ds.records) if sum(r["cls_label"]) > 0)
            clean_idx = next(i for i, r in enumerate(ds.records) if sum(r["cls_label"]) == 0)
            s_def = ds[defect_idx]
            s_cln = ds[clean_idx]
            self.assertEqual(tuple(s_def["image"].shape), (3, 256, 1024))
            self.assertEqual(tuple(s_def["seg_mask"].shape), (256, 1024))
            self.assertGreater(int(s_def["seg_mask"].max().item()), 0)
            self.assertEqual(int(s_cln["seg_mask"].max().item()), 0)
            self.assertEqual(int(s_cln["det_boxes"].shape[0]), 0)


if __name__ == "__main__":
    unittest.main()
