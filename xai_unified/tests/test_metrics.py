"""Tests minimos para las metricas localizadas de evaluate_xai_results.

Ejecucion:
    python -m unittest xai_unified/tests/test_metrics.py -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from evaluate_xai_results import (  # noqa: E402
    EPS_MEAN_FLOOR,
    EPS_MEAN_REL,
    MAX_RATIO,
    _build_bbox_mask,
    _compute_metrics,
)


def _full_bbox_mask(shape):
    mask = np.zeros(shape, dtype=bool)
    h, w = shape
    mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
    return mask


class TestActivationInsideRatio(unittest.TestCase):
    def test_bounded_random_positive(self):
        rng = np.random.default_rng(0)
        for _ in range(30):
            hm = rng.random((32, 32)).astype(np.float32) + 1e-3
            mask = rng.random((32, 32)) > 0.5
            metrics, _ = _compute_metrics(hm, mask, topk_pct=10.0)
            value = metrics["activation_inside_bbox_ratio"]
            if not math.isnan(value):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_zero_heatmap_returns_nan_with_obs(self):
        hm = np.zeros((16, 16), dtype=np.float32)
        mask = _full_bbox_mask(hm.shape)
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertTrue(math.isnan(metrics["activation_inside_bbox_ratio"]))
        self.assertTrue(math.isnan(metrics["inside_outside_mean_ratio"]))
        self.assertTrue(math.isnan(metrics["top10_inside_bbox_ratio"]))
        self.assertIn("near_zero_total_activation", obs)


class TestInsideOutsideMeanRatio(unittest.TestCase):
    def test_near_zero_outside_mean_returns_nan(self):
        # Outside ~= 1e-15 (noise residual), inside fuerte. El sistema antiguo
        # devolveria un ratio del orden de 1e15.
        hm = np.full((32, 32), 1e-15, dtype=np.float64)
        mask = _full_bbox_mask(hm.shape)
        hm[mask] = 1.0
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertTrue(math.isnan(metrics["inside_outside_mean_ratio"]))
        self.assertTrue(
            "near_zero_outside_mean" in obs or "ratio_above_cap" in obs,
            f"obs inesperadas: {obs}",
        )

    def test_zero_outside_mean_returns_nan_not_inf(self):
        hm = np.zeros((32, 32), dtype=np.float64)
        mask = _full_bbox_mask(hm.shape)
        hm[mask] = 1.0  # outside todo cero exacto
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        ratio = metrics["inside_outside_mean_ratio"]
        self.assertFalse(math.isinf(ratio))
        self.assertTrue(math.isnan(ratio))

    def test_normal_case_finite_and_capped(self):
        rng = np.random.default_rng(42)
        hm = rng.random((64, 64)).astype(np.float64) + 0.5
        mask = _full_bbox_mask(hm.shape)
        # Hacer que dentro sea claramente mayor pero no extremo.
        hm[mask] *= 2.0
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        value = metrics["inside_outside_mean_ratio"]
        self.assertFalse(math.isnan(value))
        self.assertFalse(math.isinf(value))
        self.assertLess(value, MAX_RATIO)
        self.assertGreater(value, 0.0)


class TestTop10InsideRatio(unittest.TestCase):
    def test_bounded(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            hm = rng.random((32, 32)).astype(np.float32)
            mask = rng.random((32, 32)) > 0.5
            metrics, _ = _compute_metrics(hm, mask, topk_pct=10.0)
            value = metrics["top10_inside_bbox_ratio"]
            if not math.isnan(value):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_uniform_heatmap_falls_back_to_area_proxy(self):
        hm = np.full((20, 20), 0.5, dtype=np.float64)
        mask = _full_bbox_mask(hm.shape)
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertIn("top10_uniform_heatmap_used_area_proxy", obs)
        value = metrics["top10_inside_bbox_ratio"]
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)
        # area de la mascara = (10x10) sobre (20x20) = 0.25
        self.assertAlmostEqual(value, 0.25, places=2)

    def test_too_small_heatmap_nan(self):
        hm = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
        mask = np.array([True, False, True, False, True])
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertTrue(math.isnan(metrics["top10_inside_bbox_ratio"]))
        self.assertIn("heatmap_too_small_for_topk", obs)


class TestNaNInfHandling(unittest.TestCase):
    def test_heatmap_with_nan_marked(self):
        hm = np.ones((16, 16), dtype=np.float64)
        hm[0, 0] = np.nan
        mask = _full_bbox_mask(hm.shape)
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertTrue(math.isnan(metrics["activation_inside_bbox_ratio"]))
        self.assertTrue(math.isnan(metrics["inside_outside_mean_ratio"]))
        self.assertTrue(math.isnan(metrics["top10_inside_bbox_ratio"]))
        self.assertIn("heatmap_contains_nan_or_inf", obs)

    def test_heatmap_with_inf_marked(self):
        hm = np.ones((16, 16), dtype=np.float64)
        hm[1, 1] = np.inf
        mask = _full_bbox_mask(hm.shape)
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertTrue(math.isnan(metrics["inside_outside_mean_ratio"]))
        self.assertIn("heatmap_contains_nan_or_inf", obs)

    def test_empty_heatmap(self):
        hm = np.zeros((0, 0), dtype=np.float64)
        mask = np.zeros((0, 0), dtype=bool)
        metrics, obs = _compute_metrics(hm, mask, topk_pct=10.0)
        self.assertIn("empty_heatmap", obs)


class TestBuildBboxMask(unittest.TestCase):
    def test_bbox_outside_image_skipped(self):
        # Imagen 100x100, bbox totalmente fuera.
        bboxes = [[200, 200, 250, 250]]
        mask, n_used, obs = _build_bbox_mask(bboxes, (100, 100))
        self.assertEqual(n_used, 0)
        self.assertIn("invalid_bbox_skipped", obs)

    def test_bbox_partially_outside_clipped(self):
        # Bbox sale por la derecha.
        bboxes = [[50, 50, 150, 80]]
        mask, n_used, obs = _build_bbox_mask(bboxes, (100, 100))
        self.assertEqual(n_used, 1)
        self.assertIn("bbox_clipped_to_image", obs)
        # Comprobacion espacial basica.
        self.assertTrue(mask[60, 60])
        self.assertFalse(mask[60, 0])

    def test_bbox_zero_area(self):
        bboxes = [[10, 10, 10, 20]]  # ancho cero
        mask, n_used, obs = _build_bbox_mask(bboxes, (100, 100))
        self.assertEqual(n_used, 0)
        self.assertIn("invalid_bbox_skipped", obs)


class TestEpsilonsExposed(unittest.TestCase):
    def test_constants_sane(self):
        self.assertGreater(EPS_MEAN_FLOOR, 0)
        self.assertGreater(EPS_MEAN_REL, 0)
        self.assertGreaterEqual(MAX_RATIO, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
