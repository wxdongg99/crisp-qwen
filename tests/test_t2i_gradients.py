"""Analytic controls for probe signs, ranks and validation-free selection."""

import importlib.util
import unittest
from pathlib import Path
import tempfile
import numpy as np

from research.t2i.t2i_gradient_select import decide, metrics, policies, transfer


class Geometry(unittest.TestCase):
    def test_three_distinct_vectors(self):
        independent = metrics(np.eye(3))
        self.assertAlmostEqual(independent["cos"], 0)
        self.assertAlmostEqual(independent["rank"], 1)
        same = metrics(np.ones((3, 3)))
        self.assertAlmostEqual(same["rank"], 1 / 3, places=6)
        self.assertAlmostEqual(same["normalized"], 1)
        opposite = metrics(np.outer([1.0, -2, 1], [1.0, -2, 1]))
        self.assertAlmostEqual(opposite["conflict"], 2 / 3)
        self.assertAlmostEqual(opposite["cos"], -1 / 3)
        with self.assertRaises(ValueError):
            metrics(np.zeros((4, 4)))

    def test_unequal_baselines_and_next_recipient(self):
        # Gradient vectors 1, -2 and 3. First-order transfer (-.2,-.6,.3).
        trial = np.array([[5, 2.2, 4.9, 0.1], [2, 9.6, 1.6, 0.1], [9, 4.7, 8.1, 0.1]])
        v = transfer(np.outer([1, -2, 3], [1, -2, 3]), trial)
        self.assertAlmostEqual(v["gain"], -0.5 / 16)
        self.assertAlmostEqual(v["proxy"], v["gain"])
        self.assertAlmostEqual(v["self_gain"], 1.4 / 16)
        self.assertEqual(v["agreement"], 1)
        self.assertEqual(v["positive"], 1 / 3)

    def test_past_only_rollback(self):
        steps = np.arange(100, 1001, 100)
        for tail in (-1, 1):
            x = [-1, 0, 1, -1, 0] + [tail] * 5
            self.assertEqual(decide(steps, x), (400, 500, True))
        self.assertEqual(decide(steps, [1] * 9 + [-1]), (1000, 1000, False))
        self.assertEqual(decide(steps, [0] * 10), (200, 300, True))
        self.assertEqual(decide(steps, [1] * 10, limit=800), (800, 800, False))

    def test_ignores_injected_validation_and_checks_cost(self):
        steps = np.arange(10, 1001, 10)
        rows = [
            dict(
                gain=-1,
                normalized=1,
                cheap=-1,
                rank=0.7,
                conflict=0.2,
                cos=1,
                early_cos=1,
                mid_cos=1,
                late_cos=1,
            )
            for _ in range(400)
        ]
        original = dict(policies(steps, rows, True))
        for i, r in enumerate(rows):
            r.update(val_loss=i, accuracy=-i)
        self.assertEqual(original, dict(policies(steps, rows, True)))
        self.assertEqual(original["P2_transfer"], (200, 210, True))
        self.assertEqual(original["sparse_cheap"], (200, 200, True))
        self.assertEqual(original["sparse_cos"], (800, 800, False))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Scoring environment")
    def test_unsealed_results_not_evaluated(self):
        from research.t2i.t2i_gradient_score import verify, assess, aggregate

        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                verify(Path(d))
        choices = [
            dict(panel="original", group="grid/test", selected=200, cost=300, method="test", trigger=1)
        ]
        rows = assess(choices, {("original", "grid/test"): {200: np.ones(4) * 1.03, 500: np.ones(4)}})
        self.assertAlmostEqual(rows[0]["excess"], 3)
        self.assertTrue(all(v["within5"] == 1 and not v["meets"] for v in aggregate(rows)))
