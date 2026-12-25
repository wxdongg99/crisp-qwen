"""Verify all-pairs symmetry/shift scores independently of FFT precision and device."""

import importlib.util
from itertools import combinations, product
import unittest

import numpy as np

from research.t2i.t2i_shape_panel import intersections, iou, nearest_label, normalize, two_way
from research.t2i.t2i_shape_summary import expected_best, panel_summary


def brute(a, b):
    y, x = np.nonzero(a)
    best = 0
    for k, mirror in product(range(4), (True, False)):
        rot = np.rot90(b, k)
        u, v = np.nonzero(np.fliplr(rot) if mirror else rot)
        off = 2 * len(a)
        shift = (y[:, None] - u) * off + (x[:, None] - v)
        best = max(best, int(np.unique(shift, return_counts=True)[1].max()))
    return best


class PanelTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires Torch")
    def test_fft_against_integer_shift_histogram(self):
        x = np.random.default_rng(53).random((7, 9, 9)) < 0.22
        x[0] = False
        x[0, 0, 0] = True
        x[1] = True
        x[3] = np.rot90(x[2], 3)[:, ::-1]
        exact = np.array([[brute(a, b) for b in x] for a in x])
        for tile in (1, 3, 8):
            scores, _ = intersections(x, "cpu", tile)
            np.testing.assert_array_equal(scores, exact)
        self.assertEqual(iou(scores)[2, 3], 1)
        with self.assertRaises(ValueError):
            intersections(~x, "cpu")

    def test_cropped_thin_mask_survives(self):
        x = np.zeros((256, 256), bool)
        x[0, 0] = True
        x[255, 255] = True
        a = np.zeros_like(x)
        a[30:33, 110] = True
        r = normalize([x, a])
        self.assertEqual(int(r[0].sum()), 2)
        self.assertEqual(r[1].sum(1).min(), 85)
        with self.assertRaises(ValueError):
            normalize([x], 64)

    def test_ties_by_class_and_directions(self):
        out = nearest_label(np.array([[0.7, 0.7, 0.7], [0.6, 0.5, 0.8]]), ["a", "a", "b"], "a")
        np.testing.assert_allclose(out, [0.5, 0])
        sim = np.array([[1, 0.2], [0.2, 1]])
        res = two_way(sim, sim, np.array([[1, 0.1], [0.9, 0.2]]))
        self.assertAlmostEqual(res["fidelity"], 0.95)
        self.assertAlmostEqual(res["coverage"], 0.6)
        self.assertEqual(res["pairs"], 1)

    def test_exact_balanced_subsets(self):
        sim = np.random.default_rng(7).random((8, 3))
        for k in (1, 3, 8):
            exact = np.mean([sim[list(ids)].max(0) for ids in combinations(range(8), k)], axis=0)
            np.testing.assert_allclose(expected_best(sim, k), exact)
        with self.assertRaises(ValueError):
            expected_best(sim, 9)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Requires SciPy")
    def test_validation_never_enters_strict_scores(self):
        m = np.eye(4, dtype=bool)
        raw = np.stack([m] * 9)
        h = np.eye(9, dtype=np.int32) * 4
        h[:3, 3] = 4
        h[3, :3] = 4
        compare = panel_summary(raw, h, 3, 3, ["a", "a", "b"], "a")
        self.assertEqual(compare(0)["fidelity"], 1)
        self.assertEqual(compare(1)["fidelity"], 0)
        self.assertEqual(compare(1)["real_count"], 2)
        self.assertEqual(compare(1)["distinct"], 1)
