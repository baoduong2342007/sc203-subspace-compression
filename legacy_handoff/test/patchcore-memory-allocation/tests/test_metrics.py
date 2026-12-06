import unittest

import numpy as np

from patchcore_budget.maps import resize_map, smooth_map
from patchcore_budget.metrics import aupro, binary_auroc


class MetricTests(unittest.TestCase):
    def test_auroc_perfect_reversed_and_tied(self):
        self.assertEqual(binary_auroc([0, 1], [0, 1]), 1)
        self.assertEqual(binary_auroc([0, 1], [1, 0]), 0)
        self.assertEqual(binary_auroc([0, 1], [5, 5]), 0.5)

    def test_auroc_ties_match_pairwise_definition(self):
        labels = np.array([0, 1, 0, 1, 0])
        scores = np.array([1, 2, 2, 3, 3])
        pos, neg = scores[labels == 1], scores[labels == 0]
        expected = np.mean((pos[:, None] > neg) + 0.5 * (pos[:, None] == neg))
        self.assertAlmostEqual(binary_auroc(labels, scores), expected)

    def test_undefined_one_class(self):
        self.assertIsNone(binary_auroc([0, 0], [0, 1]))
        self.assertIsNone(aupro(np.zeros((1, 2, 2)), np.zeros((1, 2, 2))))

    def test_bad_labels_and_nonfinite_scores_rejected(self):
        for labels, scores in (([0, 2], [0, 1]), ([0, 1], [0, np.nan]), ([0], [0, 1])):
            with self.assertRaises(ValueError):
                binary_auroc(labels, scores)

    def test_aupro_perfect_even_with_vertical_segment_at_zero_fpr(self):
        masks = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]]])
        self.assertAlmostEqual(aupro(masks, masks.astype(float)), 1)

    def test_aupro_weights_regions_equally(self):
        masks = np.zeros((1, 3, 5), dtype=np.uint8)
        masks[0, 0, 0] = 1
        masks[0, 2, 3:5] = 1
        maps = np.full(masks.shape, 0.5)
        maps[0, 0, 0] = 1
        maps[0, 2, 3:5] = 0
        self.assertAlmostEqual(aupro(masks, maps), 0.5)

    def test_aupro_tied_scores_uses_linear_interpolation(self):
        masks = np.array([[[1, 0], [0, 0]]])
        self.assertAlmostEqual(aupro(masks, np.ones_like(masks)), 0.15)

    def test_aupro_does_not_connect_regions_between_images(self):
        masks = np.array([[[1, 0], [0, 0]], [[1, 0], [0, 0]]])
        maps = np.array([[[1, 0.5], [0.5, 0.5]], [[0, 0.5], [0.5, 0.5]]])
        self.assertAlmostEqual(aupro(masks, maps), 0.5)

    def test_aupro_vertical_rise_exactly_at_limit_has_zero_area(self):
        masks = np.array([[[0] * 10 + [1]]])
        maps = np.array([[[10, 9, 8, 6, 5, 4, 3, 2, 1, 0, 7]]])
        self.assertAlmostEqual(aupro(masks, maps), 0)

    def test_aupro_single_region_matches_analytic_step_area(self):
        # One foreground pixel: its PRO curve is a unit step after k false
        # positives. This checks cutoff endpoints and vertical interior steps
        # against geometry, without copying the production curve algorithm.
        masks = np.array([[[0] * 10 + [1]]])
        for limit in (0.1, 0.2, 0.3, 0.35, 0.7, 1.0):
            for k in range(11):
                with self.subTest(limit=limit, higher_background=k):
                    maps = np.array([[list(range(10)) + [9.5 - k]]])
                    expected = max(0, 1 - (k / 10) / limit)
                    self.assertAlmostEqual(aupro(masks, maps, limit), expected)

    def test_aupro_tied_foreground_at_limit_retains_sloping_area(self):
        masks = np.array([[[0] * 10 + [1]]])
        maps = np.array([[[10, 9, 8, 6, 5, 4, 3, 2, 1, 0, 8]]])
        self.assertAlmostEqual(aupro(masks, maps), 1 / 6)

    def test_resize_identity_and_constant(self):
        image = np.array([[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(resize_map(image, (2, 2)), image)
        np.testing.assert_allclose(resize_map(np.ones((2, 2)), (7, 9)), 1)

    def test_smoothing_preserves_shape_and_constant(self):
        np.testing.assert_allclose(smooth_map(np.ones((3, 5)), 2), 1)
