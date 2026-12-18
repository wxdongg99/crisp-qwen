"""Paired changes count flips in the same images and keep percentage units explicit."""

import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

spec = spec_from_file_location(
    "lora_budget", Path(__file__).resolve().parents[1] / "analysis/lora_budget.py"
)
budget = module_from_spec(spec)
spec.loader.exec_module(budget)


class EqualUpdateTests(unittest.TestCase):
    def test_transition_direction_and_denominator(self):
        left = dict(method="separate", seed=7, correct=3, images=4, **dict.fromkeys(budget.METRICS, 0.75))
        right = dict(left, method="shared", correct=2, accuracy=0.50, macro_ap=0.81)
        a = dict(a=True, b=False, c=True, d=True)
        b = dict(d=False, c=False, b=True, a=True)
        row = budget.difference(left, right, a, b)
        self.assertEqual((row["gained"], row["lost"], row["delta_correct"]), (2, 1, 1))
        self.assertAlmostEqual(row["delta_macro_ap_pp"], -6.0)
        self.assertAlmostEqual(row["delta_accuracy_pp"], 25.0)
        with self.assertRaisesRegex(ValueError, "seed"):
            budget.difference(left, dict(right, seed=0), a, b)
        with self.assertRaisesRegex(ValueError, "images"):
            budget.difference(left, right, a, dict(a=True, b=True, c=False, e=False))
        with self.assertRaisesRegex(ValueError, "transition"):
            budget.difference(left, dict(right, correct=3), a, b)
