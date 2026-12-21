"""Regression tests for the paired 30/200 study. The native metric check uses CRISP's CPU environment."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1] / "analysis/mvtec_transfer"


def load(name):
    spec = importlib.util.spec_from_file_location(name, DIRECTORY / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PairedComparisonTests(unittest.TestCase):
    def test_average_categories_before_computing_seed_variance(self):
        study = load("compare")
        rows = []
        for category in study.CATEGORIES:
            for method in study.METHODS:
                for i, seed in enumerate(study.SEEDS):
                    score = i / 4 if category == "grid" else 1 - i / 4
                    record = dict(category=category, method=method, seed=seed)
                    for key in study.METRICS:
                        record[key] = score
                        record["last_" + key] = score / 2
                    rows.append(record)
        for category, _, metrics in study.summaries(rows):
            if category == "macro":
                self.assertEqual(metrics["accuracy"]["mean"], 50)
                self.assertEqual(metrics["accuracy"]["sd"], 0)
                self.assertEqual(metrics["last_pro"]["mean"], 25)
            else:
                self.assertGreater(metrics["accuracy"]["sd"], 0)

    def test_native_pixel_metrics_include_ties_and_resized_boundary_pixels(self):
        if any(
            importlib.util.find_spec(pkg) is None for pkg in ("torch", "unet_utils", "scipy", "sklearn")
        ):
            self.skipTest("Requires new_crisp on PYTHONPATH")
        import torch

        metrics = load("pixel_metrics")
        gt = np.zeros((4, 32, 32), dtype=np.float32)
        gt[0, 8:17, 9:15] = 1
        gt[1, 2:7, 7:15] = 1
        truth = np.array([1, 1, 0, 0])
        scores = torch.randint(0, 8, gt.shape, generator=torch.Generator().manual_seed(3)).float() / 8
        for boundary in (0, 0.5):
            gt[1, 1, 7:15] = boundary
            panel = metrics.Metrics(gt, truth, device="cpu")
            panel.verify(scores, panel.compute(scores))
