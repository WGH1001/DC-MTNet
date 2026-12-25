# -*- coding: utf-8 -*-
"""Unit tests for deterministic seeding and YAML config utilities (pytest & unittest compatible)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from utils.config import load_config, save_resolved_config
from utils.seed import get_rng_state, make_generator, seed_everything, set_rng_state


class TestUtils(unittest.TestCase):
    def test_seed_everything_and_rng_state_roundtrip(self) -> None:
        seed_everything(42)
        a1 = np.random.rand(5)
        t1 = torch.rand(5)
        state = get_rng_state()
        a_next_1 = np.random.rand(5)
        t_next_1 = torch.rand(5)

        # Re-seed from scratch
        seed_everything(42)
        np.testing.assert_allclose(a1, np.random.rand(5))
        self.assertTrue(torch.allclose(t1, torch.rand(5)))

        # Restore mid-stream RNG state
        set_rng_state(state)
        np.testing.assert_allclose(a_next_1, np.random.rand(5))
        self.assertTrue(torch.allclose(t_next_1, torch.rand(5)))

        # Generator reproducibility
        g1 = make_generator(3407)
        g2 = make_generator(3407)
        self.assertTrue(torch.equal(torch.randperm(20, generator=g1), torch.randperm(20, generator=g2)))

    def test_config_inheritance_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_yaml = root / "base.yaml"
            child_yaml = root / "child.yaml"

            base_yaml.write_text(
                "model:\n  backbone: convnext_tiny\n  adapter:\n    rank: 32\n    use_haar: true\n"
                "train:\n  epochs: 100\n  grad_accum_steps: 1\n",
                encoding="utf-8",
            )
            child_yaml.write_text(
                "_base_: base.yaml\n"
                "model:\n  adapter:\n    rank: 16\n"
                "train:\n  grad_accum_steps: 4\n",
                encoding="utf-8",
            )

            cfg = load_config(
                child_yaml,
                overrides=["model.adapter.use_haar=false", "train.lr=0.0005"],
                data_root="/home/featurize/data/NEU-Seg",
                output_dir=root / "out",
            )
            self.assertEqual(cfg["model"]["backbone"], "convnext_tiny")
            self.assertEqual(cfg["model"]["adapter"]["rank"], 16)
            self.assertFalse(cfg["model"]["adapter"]["use_haar"])
            self.assertEqual(cfg["train"]["epochs"], 100)
            self.assertEqual(cfg["train"]["grad_accum_steps"], 4)
            self.assertAlmostEqual(cfg["train"]["lr"], 0.0005)
            self.assertEqual(cfg["data"]["root"], "/home/featurize/data/NEU-Seg")

            snap = save_resolved_config(cfg, root / "out" / "resolved.yaml")
            self.assertTrue(snap.is_file())
            reloaded = load_config(snap)
            self.assertEqual(reloaded["model"]["adapter"]["rank"], 16)

    def test_all_dataset_yaml_configs_load_cleanly(self) -> None:
        cfg_dir = Path(__file__).resolve().parent.parent / "configs" / "datasets"
        expected = ["neu_seg.yaml", "magnetic_tile.yaml", "kolektor_sdd2.yaml", "severstal.yaml", "pku_pcb.yaml"]
        for fn in expected:
            cfg = load_config(cfg_dir / fn)
            self.assertIn("data", cfg)
            self.assertIn("train", cfg)
            self.assertIn("input_size", cfg["data"])
            self.assertGreaterEqual(cfg["train"]["grad_accum_steps"], 1)


if __name__ == "__main__":
    unittest.main()
