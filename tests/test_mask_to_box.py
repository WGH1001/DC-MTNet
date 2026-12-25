# -*- coding: utf-8 -*-
"""Unit tests for mask_to_box morphological extraction, RLE decoding, and cls/seg/det consistency."""

from __future__ import annotations

import unittest

import numpy as np

from data.mask_to_box import (
    MorphBoxConfig,
    binarize_gray_mask,
    decode_severstal_multiclass_mask,
    derive_cls_label_from_mask,
    extract_boxes_from_mask,
    rle_decode_severstal,
)


class TestMaskToBox(unittest.TestCase):
    def test_empty_mask_returns_empty_boxes_and_normal_cls(self) -> None:
        mask = np.zeros((128, 128), dtype=np.uint8)
        boxes, labels, meta = extract_boxes_from_mask(mask, num_fg_classes=3)
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(labels.shape, (0,))
        self.assertEqual(meta, [])
        self.assertEqual(derive_cls_label_from_mask(mask, "binary", 3), 0)
        self.assertEqual(derive_cls_label_from_mask(mask, "multilabel", 3), [0, 0, 0])
        self.assertEqual(derive_cls_label_from_mask(mask, "multiclass_with_normal", 3), 0)

    def test_noise_filtering_and_hairline_crack_preservation(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        # 1. Tiny 3x3 speckle noise (area=9 < min_area_px=16) -> must be dropped
        mask[5:8, 5:8] = 1
        # 2. 1-px wide vertical hairline crack of length 30 (area=30 >= 16) -> must survive & expand to w>=2
        mask[20:50, 60] = 2

        cfg = MorphBoxConfig(close_kernel=3, min_area_px=16, min_box_side=2, merge_distance_px=4)
        boxes, labels, meta = extract_boxes_from_mask(mask, num_fg_classes=3, cfg=cfg)

        self.assertEqual(boxes.shape, (1, 4))
        self.assertEqual(labels.tolist(), [1])  # mask class 2 -> det label 1
        x1, y1, x2, y2 = boxes[0]
        self.assertGreaterEqual(x2 - x1, 2.0)
        self.assertAlmostEqual(y1, 20.0)
        self.assertAlmostEqual(y2, 50.0)
        self.assertEqual(meta[0]["area_px"], 30)

    def test_broken_crack_closing_and_proximity_merge(self) -> None:
        mask = np.zeros((100, 120), dtype=np.uint8)
        # Two segments of the same horizontal scratch separated by 2 px gap
        mask[40:43, 10:35] = 1
        mask[40:43, 37:65] = 1
        # Far-away second defect of same class
        mask[80:90, 90:105] = 1

        cfg = MorphBoxConfig(close_kernel=3, min_area_px=16, merge_distance_px=4)
        boxes, labels, _ = extract_boxes_from_mask(mask, num_fg_classes=1, cfg=cfg)

        # Segments 1 & 2 merge into 1 box [10, 40, 65, 43]; far box remains separate
        self.assertEqual(boxes.shape, (2, 4))
        np.testing.assert_allclose(boxes[0], [10.0, 40.0, 65.0, 43.0])
        np.testing.assert_allclose(boxes[1], [90.0, 80.0, 105.0, 90.0])
        self.assertEqual(labels.tolist(), [0, 0])

    def test_nested_ring_containment_merge(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        # Outer box
        mask[10:60, 10:14] = 1
        mask[10:60, 56:60] = 1
        mask[10:14, 10:60] = 1
        mask[56:60, 10:60] = 1
        # Inner isolated island well inside outer box (> 10 px away from rim)
        mask[30:38, 30:38] = 1

        cfg = MorphBoxConfig(close_kernel=3, min_area_px=16, merge_distance_px=2, merge_containment_thresh=0.70)
        boxes, labels, _ = extract_boxes_from_mask(mask, num_fg_classes=1, cfg=cfg)
        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], [10.0, 10.0, 60.0, 60.0])

    def test_antialiased_grayscale_binarization(self) -> None:
        raw = np.zeros((64, 64), dtype=np.uint8)
        raw[10:20, 10:20] = 4   # JPEG/antialiasing ringing artifact near 0
        raw[30:40, 30:40] = 240  # True defect foreground
        bw = binarize_gray_mask(raw, threshold=128)
        self.assertEqual(int(bw[15, 15]), 0)
        self.assertEqual(int(bw[35, 35]), 1)
        self.assertEqual(int(bw.sum()), 100)

    def test_severstal_rle_fortran_order_decode(self) -> None:
        # Column-major (H=4, W=5): column 0 = indices 1..4, column 1 = indices 5..8
        # RLE "2 2 6 3" -> col 0 rows (1, 2); col 1 rows (1, 2, 3)
        m = rle_decode_severstal("2 2 6 3", height=4, width=5)
        expected = np.zeros((4, 5), dtype=np.uint8)
        expected[1:3, 0] = 1
        expected[1:4, 1] = 1
        np.testing.assert_array_equal(m, expected)

        multi = decode_severstal_multiclass_mask({1: "2 2", 3: "6 3"}, height=4, width=5)
        self.assertEqual(set(np.unique(multi).tolist()), {0, 1, 3})
        self.assertEqual(derive_cls_label_from_mask(multi, "multilabel", 4), [1, 0, 1, 0])

    def test_morph_config_hash_deterministic(self) -> None:
        c1 = MorphBoxConfig(close_kernel=3, min_area_px=16)
        c2 = MorphBoxConfig(close_kernel=3, min_area_px=16)
        c3 = MorphBoxConfig(close_kernel=5, min_area_px=32)
        self.assertEqual(c1.config_hash(), c2.config_hash())
        self.assertNotEqual(c1.config_hash(), c3.config_hash())


if __name__ == "__main__":
    unittest.main()
