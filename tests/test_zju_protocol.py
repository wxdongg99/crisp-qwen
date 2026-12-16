"""Small regression cases for the signed run plans, shared helpers and source archive."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from zju_cls_data import class_order, method_scale
from zju_cls_data import test_batches as batch_sizes
from zju_common import atomic_save, digest, pixel_ap, read
from zju_full_bank import partition, validate_record
from zju_protocol import (
    CLASSES,
    CONFIGS,
    DEFAULT_BANK,
    HOLDOUT,
    REAL_IDS,
    TRAIN,
    VALIDATION,
    bank_plan,
    classification_plan,
    classifier_run,
    detector_plan,
    learning_rate,
    make_schedule,
)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.raw = read(CONFIGS / "zju_classification.json")

    def test_epoch_is_the_only_change_needed(self):
        for n, drops in [(40, [32, 36]), (20, [16, 18]), (7, [5, 6])]:
            plan = classification_plan(dict(self.raw, epochs=n), 2000)
            self.assertEqual(plan["steps_per_epoch"], 1250)
            self.assertEqual(plan["steps"], 1250 * n)
            self.assertEqual(plan["milestones"], drops)
            self.assertAlmostEqual(learning_rate(plan, drops[0] - 1), 1e-4)
            self.assertAlmostEqual(learning_rate(plan, drops[0]), 2e-5)
            self.assertAlmostEqual(learning_rate(plan, n - 1), 4e-6)

    def test_actual_row_count_repeat_and_batch(self):
        raw = dict(self.raw, epochs=3, repeat=2, batch_size=16)
        plan = classification_plan(raw, 64)
        self.assertEqual(plan["ids_per_pattern"], 16)
        self.assertEqual(plan["steps"], 24)
        self.assertEqual(class_order(64, 2, 16, 3).shape, (3, 8, 16))
        self.assertEqual(method_scale("cfg-12", {"12": {}}), "12")
        for bad in (dict(repeat=0), dict(batch_size=7), dict(epochs=-2), dict(seeds=[0, 0])):
            with self.assertRaises(ValueError):
                classification_plan({**raw, **bad}, 64)

    def test_historical_fields_are_checked_not_mutated(self):
        old = dict(
            self.raw, epochs=40, input_rows=2000, steps_per_epoch=1250, steps=50000, milestones=[32, 36]
        )
        del old["lr_drop_fractions"]
        before = json.dumps(old)
        self.assertEqual(classification_plan(old, 2000)["steps"], 50000)
        self.assertEqual(json.dumps(old), before)
        for key in ("input_rows", "steps_per_epoch", "steps"):
            with self.assertRaisesRegex(ValueError, key):
                classification_plan({**old, key: 1}, 2000)

    def test_frozen_protocol_and_all_methods_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "protocol.json"
            path.write_text(json.dumps(self.raw))
            manifest = root / "inputs/manifest.json"
            manifest.parent.mkdir()
            methods = {m: {"rows": 64} for m in self.raw["methods"]}
            info = dict(protocol_sha=digest(path), methods=methods)
            manifest.write_text(json.dumps(info))
            self.assertEqual(classifier_run(root)["input_rows"], 64)
            methods["base"]["rows"] += 1
            manifest.write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                classifier_run(root)
            path.write_text(json.dumps(dict(self.raw, epochs=20)))
            with self.assertRaisesRegex(ValueError, "Protocol changed"):
                classifier_run(root)

    def test_detector_uses_positive_half_batch(self):
        raw = dict(read(DEFAULT_BANK), ids_per_pattern=24, epochs=10, batch_size=12)
        plan = detector_plan(raw)
        self.assertEqual(plan["steps"], 160)
        self.assertEqual(plan["lr_milestones"], [8, 9])
        ids = make_schedule(plan["positives"], plan["epochs"], 23, plan["positives_per_batch"])
        self.assertEqual(ids.shape, (10, 16, 6))
        for epoch in ids:
            np.testing.assert_array_equal(np.sort(epoch.ravel()), np.arange(96))
        for invalid in (dict(batch_size=5), dict(updates_per_epoch=1)):
            with self.assertRaises(ValueError):
                detector_plan({**raw, **invalid})

    def test_nondefault_bank_and_render_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            path.write_text(
                json.dumps(
                    dict(
                        read(DEFAULT_BANK),
                        ids_per_pattern=24,
                        preview_per_pattern=4,
                        render_steps=11,
                        scales=[3, 12],
                    )
                )
            )
            plan = bank_plan(path)
        rows = [dict(key=f"{c}_{n:03}", label=c) for c in CLASSES for n in range(24)]
        parts = partition(rows, [r for r in rows if int(r["key"][-3:]) < 4], plan)
        self.assertEqual(sorted(map(len, parts.values())), [8, 8, 40, 40])
        row = dict(rows[0], seed=291, guide_sha="x", mask_sha="y")
        validate_record(row, dict(row, scale=12, calls=[11, 11]), plan)
        with self.assertRaises(ValueError):
            validate_record(row, dict(row, scale=3, calls=[40, 40]), plan)

    def test_dataset_contract_and_replay_order(self):
        self.assertEqual(len(REAL_IDS), TRAIN + VALIDATION + HOLDOUT)
        rows = [{"split": key} for key in ("val", "holdout", "normal", "filled")]
        self.assertEqual(batch_sizes(rows), [2, 1, 1])
        with self.assertRaises(ValueError):
            batch_sizes(rows[::-1])


class HelperTests(unittest.TestCase):
    def test_training_runtime_tracks_vendored_diffusers(self):
        import re

        from packaging.requirements import Requirement

        metadata = (CONFIGS.parent / "third_party/diffusers/UPSTREAM.md").read_text()
        pinned = re.search(r"Commit: `([a-f0-9]{40})`", metadata).group(1)
        req = next(
            Requirement(line)
            for line in (CONFIGS.parent / "requirements.txt").read_text().splitlines()
            if line.startswith("diffusers")
        )
        self.assertEqual(req.url, "git+https://github.com/huggingface/diffusers.git@" + pinned)

    def test_flow_saving_and_replay_share_checkpoints(self):
        from zju_lfp import FLOW, snapshot_steps

        self.assertIn(FLOW["replay_step"], snapshot_steps(FLOW["steps"]))
        self.assertEqual(snapshot_steps(1300, True), [120, 500, 1000, 1300])
        self.assertEqual(snapshot_steps(110, True), [110])

    def test_atomic_failure_keeps_previous_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "last.pt"
            atomic_save({"step": 4}, out)
            sha = digest(out)
            with patch("torch.save", side_effect=OSError("full")), self.assertRaises(OSError):
                atomic_save({"step": 5}, out)
            self.assertEqual(digest(out), sha)
            self.assertEqual(list(root.iterdir()), [out])
            self.assertEqual(torch.load(out, weights_only=True)["step"], 4)

    def test_pixel_ap_preserves_ties(self):
        self.assertEqual(pixel_ap(np.array([0, 0, 1, 1]), np.ones(4)), 0.5)

    def test_analysis_restore_is_complete_and_non_destructive(self):
        module = CONFIGS.parent / "analysis/restore.py"
        spec = importlib.util.spec_from_file_location("restore", module)
        archive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archive)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive.restore(root)
            paths = sorted(root.rglob("*.py"))
            self.assertGreater(len(paths), 0)
            for path in paths:
                self.assertEqual(
                    digest(path),
                    hashlib.sha256(
                        (archive.BASE / "archive" / path.relative_to(root)).read_bytes()
                    ).hexdigest(),
                )
            archive.restore(root)
            archive.restore(audit=root)
            (root / "untracked.py").write_text("# newly created")
            with self.assertRaisesRegex(ValueError, "untracked.py"):
                archive.restore(audit=root)
            paths[0].write_text("# local changes")
            with self.assertRaises(FileExistsError):
                archive.restore(root)
            self.assertEqual(paths[0].read_text(), "# local changes")
