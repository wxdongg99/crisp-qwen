"""Regression checks for sweep selection and the validation-free monitor."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from research.t2i.t2i_selection import quality, select
from research.t2i.t2i_stopping import cross_fit
from research.t2i.t2i_alignment import first_signal, lar
from research.t2i.t2i_policy import budgets, signature
from research.t2i.t2i_monitor import monitored_accelerator
from research.t2i.train_t2i_mask import collect_validation, monitoring
from crisp_qwen.core.io import write_csv
from tests.test_t2i_validation import panel


class PolicyTests(unittest.TestCase):
    def test_preset_requires_the_same_training_content_and_respects_overrides(self):
        meta = panel()
        meta["dataset"]["name"] = "mvtec"
        meta["per_class"] = 60
        for k, g in meta["groups"].items():
            g["prompt"] = k
        defaults = {"grid/glue": 400, "leather/glue": 700}
        profile = dict(
            dataset="mvtec",
            arm="repeat",
            vae="texture-fix",
            per_class=60,
            steps=defaults,
            checkpoint_steps=100,
            signatures={k: signature(meta, k) for k in defaults},
        )
        args = SimpleNamespace(
            steps=None, independent=None, checkpoint_steps=None, arm="repeat", vae="texture-fix"
        )
        # A matching historical panel does not opt a new run back into per-defect training.
        self.assertEqual(budgets(meta, args, profile)[0], {"grid": 100, "leather": 100})
        args.legacy = True
        self.assertEqual(budgets(meta, args, profile), (defaults, 100, True))
        args.legacy = False
        args.independent = True
        self.assertEqual(budgets(meta, args, profile), (defaults, 100, True))
        args.steps = 800
        self.assertEqual(budgets(meta, args, profile), ({k: 800 for k in defaults}, 100, False))
        args.steps = None
        args.independent = False
        self.assertEqual(budgets(meta, args, profile)[0], {"grid": 100, "leather": 100})
        args.legacy = True
        self.assertEqual(budgets(meta, args, profile), ({None: 500}, 250, False))
        args.legacy = False
        args.independent = True
        meta["rows"][0]["pixels"] = "changed"
        self.assertFalse(budgets(meta, args, profile)[2])

    def test_pool_only_common_steps(self):
        plan, _ = monitoring(panel(), {"grid/glue": 200, "leather/glue": 300}, 100, 100, 0)
        self.assertEqual(plan["steps"], [0, 100, 200])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {k: root / k for k in plan["ids"]}
            for k, path in runs.items():
                path.mkdir(parents=True)
                write_csv(
                    path / "validation.csv",
                    [dict(step=s, val_loss=0.02, train_loss=0.04) for s in plan["by_group"][k]],
                )
            collect_validation(root, runs, plan)
            with (root / "validation.csv").open() as f:
                self.assertEqual([int(r["step"]) for r in csv.DictReader(f)], [0, 100, 200])

    def test_quality_includes_invalid_and_excludes_duplicates_and_templates_from_fresh(self):
        if not importlib.util.find_spec("scipy"):
            self.skipTest("Requires evaluation dependencies")
        item = dict(usable=True, area_pct=1.0, exact=False, match=1.0, pixels="a", closest_iou=0.79)
        rows = [
            item,
            item,
            dict(item, pixels="b", closest_iou=0.80),
            dict(item, pixels="c", exact=True, closest_iou=1.0),
            dict(item, usable=False, area_pct=0, match=0.0),
        ]
        r = quality(rows, [1.0])
        self.assertEqual((r["valid"], r["near"], r["copies"], r["duplicates"]), (4, 2, 1, 1))
        self.assertEqual(r["fresh"], 0.2)
        self.assertAlmostEqual(r["w1_pp"], 0.2)

    def test_score_gate_earliest_tolerance_and_unpaired_rejection(self):
        r = dict(
            group="a/b", n=64, seed=23, fresh=0.5, shape=0.5, area_fit=0.8, val_loss=0.1, valid_rate=1.0
        )
        rows = [
            dict(r, step=200),
            dict(r, step=300, shape=0.51),
            dict(r, step=400, shape=1.0, valid_rate=0.9),
        ]
        self.assertEqual(select(rows)[0]["step"], 200)
        rows[2]["seed"] = 1
        with self.assertRaisesRegex(ValueError, "candidates"):
            select(rows)

    def test_lar_and_causal_prefix(self):
        self.assertAlmostEqual(lar(1, 1, 1, 64), 1)
        self.assertAlmostEqual(lar(64, 64, 64, 64), 0.5)
        rows = [
            dict(step=i * 100, lar=1 - i * 0.01, fg_lar=0.5, rank=2.0, clean_rank=2.0, correlation=0.99)
            for i in range(6)
        ]
        self.assertIsNone(first_signal(rows[:3], "joint"))
        self.assertEqual(first_signal(rows[:4], "joint"), 300)
        rows[-1]["correlation"] = 0.0
        self.assertEqual(first_signal(rows, "joint"), 300)
        groups = ("grid/a", "leather/b")
        scores = {g: {s: {"score": s / 500} for s in (200, 300, 400, 500)} for g in groups}
        traces = {g: rows for g in groups}
        before, _ = cross_fit(scores, traces)
        scores[groups[0]][300]["score"] = 100
        after, _ = cross_fit(scores, traces)
        self.assertEqual(before[groups[0]], after[groups[0]])

    def test_signal_only_always_skips_validation(self):
        class Base:
            num_processes = 1

            def init_trackers(self):
                pass

            def prepare_model(self, m):
                return m

            def log(self, *args, **kwargs):
                pass

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            example = {"grid/a": dict(step=0, rank=4.0, correlation=None)}
            with patch("research.t2i.t2i_monitor.measure", return_value=example), patch(
                "research.t2i.t2i_monitor.validate"
            ) as val:
                acc = monitored_accelerator(
                    Base, [], {}, {}, root, probes={"grid/a": None}, feature_steps=[0]
                )()
                acc.prepare_model(None)
                acc.init_trackers()
                val.assert_not_called()
            self.assertTrue((root / "alignment.csv").is_file())
            self.assertFalse((root / "validation.csv").exists())
