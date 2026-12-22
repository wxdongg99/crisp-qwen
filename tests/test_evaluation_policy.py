"""Protocol and metric checks which run in the lightweight CI environment."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from crisp_qwen.evaluation.zju.summary import report, result_row
from crisp_qwen.evaluation.zju.prepare import prepare_protocol
from crisp_qwen.core.io import read
from crisp_qwen.data.zju.pairs import normal_rgb
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT
from crisp_qwen.core.io import CONFIGS


class EvaluationPolicy(unittest.TestCase):
    def test_mask_coverage_uses_generated_bounds_and_keeps_duplicate_slots(self):
        from analysis.classification_balance import coverage

        bank = [dict(label=k, area=n, mask_sha=str(n), base="a") for k in CLASSES for n in (10, 10, 20)]
        real = [dict(label=k, area=n, split="holdout") for k in CLASSES for n in (9, 10, 20, 21)]
        rows = coverage(bank, real)
        for v in rows.values():
            self.assertEqual((v["count"], v["distinct_masks"]), (3, 2))
            self.assertEqual(v["holdout"], dict(below=1, within=2, above=1))
            self.assertEqual(v["train"], dict(below=0, within=0, above=0))

    def test_no_base_and_frozen_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for label in ("pattern_lora", None):
                data = SimpleNamespace(name=label, rows=[{}] * 16, sha="abc")
                folder = d / (label or "cfg")
                folder.mkdir()

                def build(include_base):
                    return prepare_protocol(
                        data, folder, CONFIGS / "zju_classification.json", None, include_base
                    )

                self.assertNotIn("base", build(False)["methods"])
                self.assertNotIn("base", build(None)["methods"])
                with self.assertRaisesRegex(ValueError, "frozen"):
                    build(True)
            self.assertIn(
                "base",
                prepare_protocol(data, d, CONFIGS / "zju_classification.json", None, None)["methods"],
            )

    def test_per_seed_macro_and_no_duplicate_base(self):
        cls = dict(correct=18, n=HOLDOUT, accuracy=0.5, macro_f1=0.4, recall=[0.5] * 4)
        rows = []
        for i, ap in enumerate(([0.8, 0.1, 0.1, 0.2], [0.4, 0.2, 0.1, 0.1])):
            metrics = dict(
                ap_p=0.7,
                auroc_p=0.9,
                f1_p=0.5,
                pro=0.5,
                auroc_i=0.7,
                small_ap=0.03,
                large_ap=0.8,
                class_ap=dict(zip(CLASSES, ap)),
            )
            rows.append(result_row("demo", i, cls, metrics))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            report(d, rows)
            summary = read(d / "paired_summary.json")["demo"]
            self.assertAlmostEqual(summary["macro_ap"]["mean"], 0.25)
            self.assertAlmostEqual(summary["macro_ap"]["sample_sd"], np.std([0.3, 0.2], ddof=1))
            self.assertEqual(summary["small_ap"]["mean"], 0.03)
            self.assertLess(
                (d / "REPORT.md").read_text().index("布种平均 AP"),
                (d / "REPORT.md").read_text().index("|总体 AP-P"),
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                report(d, rows + [rows[0]])

    def test_normal_resize_matches_png_and_historical_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normal.jpg"
            Image.fromarray(np.random.default_rng(17).integers(0, 256, (512, 512), dtype=np.uint8)).save(
                path
            )
            with Image.open(path) as source:
                for name, kernel in (
                    ("lanczos", Image.Resampling.LANCZOS),
                    ("bicubic", Image.Resampling.BICUBIC),
                ):
                    expected = source.resize((256, 256), kernel).convert("RGB")
                    self.assertEqual(expected.tobytes(), normal_rgb(path, name).tobytes())
