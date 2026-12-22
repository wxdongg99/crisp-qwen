"""Seed, epoch selection, pairing and macro reporting invariants."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import crisp_qwen.evaluation.native.entry as evaluator
import crisp_qwen.workflow.batch as experiment_batch


class CrispContracts(unittest.TestCase):
    def test_classifier_selection_uses_last_batch_but_records_all_examples(self):
        labels = np.zeros(101, dtype=int)
        predictions = np.zeros(101, dtype=int)
        predictions[-1] = 1
        x = evaluator.classification_scores(predictions, labels)
        self.assertAlmostEqual(x["accuracy"], 100 / 101)
        self.assertEqual(evaluator.selection("cls", x), 0)
        predictions[:] = 1
        predictions[-1] = 0
        y = evaluator.classification_scores(predictions, labels)
        self.assertEqual(evaluator.selection("cls", y), 1)
        self.assertAlmostEqual(y["accuracy"], 1 / 101)

    def test_detector_selection_excludes_image_ap_and_preserves_first_tie(self):
        x = dict(auroc_i=0.5, auroc_p=0.75, ap_p=0.25, pro=0.5, ap_i=1.0)
        self.assertEqual(evaluator.selection("loc", x), 2.0)
        self.assertEqual(evaluator.selection("loc", dict(x, ap_i=0)), 2.0)
        self.assertRaises(ValueError, evaluator.selection, "loc", dict(x, pro=float("nan")))

    def test_detects_changed_schedule_in_an_otherwise_paired_result(self):
        left = dict(
            seed=0,
            task="cls",
            category="part",
            classes=["a", "b"],
            initial="x",
            schedule="s",
            epochs=30,
            examples=100,
            steps=30,
            bs=8,
            torch="fixture",
            device="cpu",
            method="qwen",
            program="p",
            source="one",
            engine="e",
            lr=0.0001,
            real="real",
            conditions="triples",
        )
        right = dict(left, method="crisp", source="two")
        evaluator.check_pair(left, right)
        for field in (
            "initial",
            "schedule",
            "classes",
            "seed",
            "program",
            "device",
            "conditions",
            "real",
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluator.check_pair(left, dict(right, **{field: "mismatch"}))

    def test_nonstandard_class_counts_and_arbitrary_remainders(self):
        if not importlib.util.find_spec("torch") or not importlib.util.find_spec("unet_utils"):
            self.skipTest("Use the CRISP interpreter")
        from crisp_qwen.evaluation.native.panel import schedule, seed_all

        seed_all(12)
        idx = schedule(30, 2, "cls", 3, 4, samples=3)
        for row in idx:
            np.testing.assert_array_equal(np.bincount(row), [5] * 6)
        seed_all(12)
        loc = schedule(500, 2, "loc", 3, 4, samples=3)
        self.assertTrue(loc.min() >= 0 and loc.max() == 9)
        seed_all(12)
        np.testing.assert_array_equal(loc, schedule(500, 2, "loc", 3, 4, samples=3))

    def test_macro_pools_per_seed_and_skips_single_class_for_accuracy(self):
        rows = []
        for cat in ["one", "two", "single"]:
            for i in (0, 1):
                m = dict(auroc_p=0.5)
                if cat != "single":
                    m["accuracy"] = float(i if cat == "one" else 1 - i)
                rows.append(dict(category=cat, method="a", seed=i, selected=m, final=m))
        result = experiment_batch.aggregate(rows)
        self.assertEqual(result["a"]["selected"]["accuracy"]["mean"], 0.5)
        self.assertEqual(result["a"]["selected"]["accuracy"]["sd"], 0.0)
        self.assertEqual(result["a"]["selected"]["accuracy"]["categories"], 2)
        self.assertEqual(result["a"]["selected"]["auroc_p"]["categories"], 3)
        with self.assertRaises(ValueError):
            experiment_batch.aggregate(rows[:-1])
        with self.assertRaises(ValueError):
            experiment_batch.aggregate(rows + rows[:1])

    def test_merge_requires_distinct_workers_complete_coverage_and_shared_protocol(self):
        import tempfile
        from crisp_qwen.core.io import read, atomic_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = []
            for i, key in enumerate(["screw", "grid"]):
                task = root / f"worker-{i}.json"
                payload = dict(
                    categories=["screw", "grid"],
                    assignments=[["screw"], ["grid"]],
                    index=i,
                    protocol=dict(dataset="mvtec", method="q", seeds=[1], paired=False),
                    runs={key: "run-sha"},
                    rows=[
                        dict(
                            category=key,
                            method="q",
                            seed=1,
                            epochs=dict(cls=1),
                            selected=dict(accuracy=0.3),
                            final=dict(accuracy=0.2),
                        )
                    ],
                )
                experiment_batch.write_bundle(task, payload)
                files.append(task)
            for invalid in (files[:1], [files[0], files[0]]):
                with self.assertRaises(ValueError):
                    experiment_batch.collect(root / "missing", invalid)
            experiment_batch.collect(root / "combined", files)
            self.assertAlmostEqual(
                read(root / "combined/summary.json")["metrics"]["q"]["selected"]["accuracy"]["mean"], 0.3
            )
            data = read(files[0])
            data["payload"]["rows"][0]["selected"]["accuracy"] = 1.0
            atomic_json(files[0], data)
            with self.assertRaises(ValueError):
                experiment_batch.collect(root / "wrong", files)
