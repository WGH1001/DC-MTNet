# -*- coding: utf-8 -*-
"""Unit tests for Industrial-C 5x5 pure-inference corruption pipeline."""

from __future__ import annotations

import unittest

import numpy as np

from data.corruptions import CORRUPTION_TYPES, SEVERITY_LEVELS, build_corruption_fn


class TestCorruptions(unittest.TestCase):
    def setUp(self) -> None:
        # Textured industrial-like synthetic pattern (not flat) so blur/JPEG show real differences
        rng = np.random.default_rng(123)
        yy, xx = np.meshgrid(np.arange(128), np.arange(160), indexing="ij")
        base = ((np.sin(xx / 4.0) * 40 + np.cos(yy / 6.0) * 30 + 128)).clip(0, 255)
        img = np.stack([base, base * 0.95, base * 0.90], axis=-1)
        img = np.clip(img + rng.normal(0, 5, size=img.shape), 0, 255).astype(np.uint8)
        # Add crisp synthetic scratch line
        img[60:62, 20:140, :] = 240
        self.img = img

    def test_all_5x5_corruptions_shape_dtype_determinism_and_monotonicity(self) -> None:
        for ctype in CORRUPTION_TYPES:
            diffs = []
            for sev in SEVERITY_LEVELS:
                fn = build_corruption_fn(ctype, sev, base_seed=42)
                out1 = fn(self.img, 7)
                out2 = fn(self.img, 7)

                self.assertEqual(out1.shape, self.img.shape, f"{ctype} sev={sev} shape mismatch")
                self.assertEqual(out1.dtype, np.uint8, f"{ctype} sev={sev} dtype mismatch")
                np.testing.assert_array_equal(out1, out2, f"{ctype} sev={sev} not deterministic")

                l1 = float(np.mean(np.abs(out1.astype(np.float32) - self.img.astype(np.float32))))
                diffs.append(l1)

            # Severity 5 must degrade strictly more than Severity 1
            self.assertGreater(
                diffs[-1],
                diffs[0],
                f"{ctype} expected sev=5 degradation ({diffs[-1]:.2f}) > sev=1 ({diffs[0]:.2f})",
            )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            build_corruption_fn("unknown_noise", 1)
        with self.assertRaises(ValueError):
            build_corruption_fn("gaussian_noise", 6)


if __name__ == "__main__":
    unittest.main()
