"""Cheap checks for intervention direction, matched evaluation and the reference-free sampler."""

import importlib.util
import unittest

import numpy as np
from research.t2i.t2i_split_prepare import assign
from research.t2i.t2i_split_render import ARMS, SEEDS, split_at
from research.t2i.t2i_split_loss import route

SCIENCE = all(importlib.util.find_spec(name) is not None for name in ("scipy", "cv2"))


class SplitControls(unittest.TestCase):
    def test_table_uses_actual_t_not_schedule_index(self):
        times = np.array([875, 625, 375, 125])
        values = {300: np.array([[1.0, 2, 3, 4]]), 800: np.array([[5.0, 6, 7, 8]])}
        results = {name: route(values, times, *pair) for name, pair in ARMS.items()}
        np.testing.assert_equal(results["C"], [[1, 2, 7, 8]])
        np.testing.assert_equal(results["D"], [[5, 6, 3, 4]])
        np.testing.assert_equal(results["A"] + results["B"], results["C"] + results["D"])
        np.testing.assert_equal(
            route({k: v[:, ::-1] for k, v in values.items()}, times[::-1], 300, 800),
            results["C"][:, ::-1],
        )
        with self.assertRaises(ValueError):
            route(values, [1, 2, 3, 4], 300, 800)

    def test_threshold_is_not_half_the_steps(self):
        times = np.r_[np.linspace(1000, 500, 25), np.linspace(486, 20, 15)]
        self.assertEqual(split_at(times), 25)
        with self.assertRaises(ValueError):
            split_at(times[::-1])

    def test_whole_panels_and_disjoint_seeds(self):
        self.assertEqual({assign(i, 1) for i in range(28)}, {(0, 0)})
        self.assertEqual(assign(26, 10), (6, 0))
        sets = [set(range(s, s + n)) for s, n in SEEDS.values()]
        self.assertFalse(sets[0] & sets[1])


@unittest.skipUnless(SCIENCE, "Requires CRISP evaluation dependencies")
class PairedMeasures(unittest.TestCase):
    def test_orthogonal_weight_switches(self):
        from research.t2i.t2i_split_table import contrasts
        from research.t2i.t2i_split_metrics import PAIRS

        for name, (old, new) in PAIRS.items():
            i = int(name.startswith("low"))
            self.assertEqual((ARMS[old][i], ARMS[new][i]), (300, 800))
            self.assertEqual(ARMS[old][1 - i], ARMS[new][1 - i])
        dif = contrasts(2, 14, 4, 12)
        self.assertEqual((dif["high"], dif["low"], dif["interaction"]), (10, 2, 0))

    def test_movement_vs_outline_and_energy(self):
        from research.t2i.t2i_split_metrics import relative_difference, cross

        a = np.zeros((256, 256), bool)
        a[35:60, 35:55] = True
        b = np.roll(a, 30, axis=0)
        q = relative_difference(a, b)
        self.assertAlmostEqual(q["centroid"], 30.0)
        self.assertEqual(q["area_change"], 0.0)
        self.assertEqual(q["aligned_change"], 0.0)
        for cut in ("8", "16", "32"):
            self.assertAlmostEqual(q["low" + cut] + q["high" + cut], 1.0)
        self.assertFalse(cross(dict(A=a, B=a, C=b, D=a & False)))

    def test_exclusion_uses_same_seeds_on_both_sides(self):
        from research.t2i.t2i_split_fresh import keep

        a = dict(usable=True, exact=False, seed=1, closest_iou=0.71, similarity=0.70)
        b = dict(a, similarity=0.85)
        self.assertFalse(keep(a, b, True))
        self.assertTrue(keep(b, a, False))
        self.assertFalse(keep(a, dict(a, closest_iou=0.8), False))
        with self.assertRaises(ValueError):
            keep(a, dict(a, seed=2), True)

    def test_pairwise_replay_and_tie_handling(self):
        from research.t2i.t2i_split_metrics import lookup, bank
        from research.t2i.t2i_diversity import distances

        m = np.zeros((256, 256), bool)
        m[8:12, 12:28] = True
        copy = np.roll(np.rot90(m), 6, axis=0)
        templates = bank([m, copy], {"a": [0], "b": [1]}, False)
        match, scores = lookup(m, "a", templates)
        self.assertEqual((match, scores), (0.5, [1.0]))
        self.assertEqual(distances([m, copy], 256)[0, 1], 0.0)
