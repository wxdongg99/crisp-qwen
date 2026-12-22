"""Classification winner, tie, resume, and separate validation/holdout contracts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from crisp_qwen.evaluation.zju.summary import report
from crisp_qwen.evaluation.zju.classifier import export_classifier
from crisp_qwen.evaluation.zju.verify_classifier import verify_winner
from crisp_qwen.evaluation.zju.panels import final_outputs, final_results, winning_epoch
from crisp_qwen.evaluation.zju.engine import BestEpoch
from crisp_qwen.core.io import atomic_json, read
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT, VALIDATION
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.data.spec import REAL_IDS
from crisp_qwen.data.zju.protocol import classification_plan


class ClassifierSelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.rows = [
            dict(key=k, label=k.split("_")[0], split=s) for k, s in REAL_IDS.items() if s != "train"
        ]
        holdout = [row for row in self.rows if row["split"] == "holdout"]
        for split in ["normal", "filled"]:
            self.rows.extend(dict(row, split=split) for row in holdout)
        classes = len(CLASSES)
        self.test = torch.eye(classes)[[CLASSES.index(r["label"]) for r in self.rows]][:, None, None, :]
        self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(classes, classes, bias=False))
        self.selector = BestEpoch(self.test, self.rows)
        self.history = []

    def step(self, scale):
        with torch.no_grad():
            self.net[1].weight.copy_(torch.eye(len(CLASSES)) * scale)
        row = dict(epoch=len(self.history) + 1)
        self.selector.observe(self.net, row)
        self.assertTrue(self.net.training)
        self.assertEqual(len(row["validation_predictions"]), HOLDOUT + VALIDATION)
        self.history.append(row)

    def test_default_and_frozen_protocols(self):
        template = read(CONFIGS / "zju_classification.json")
        self.assertEqual(template["selection"], "final")
        self.assertEqual(
            classification_plan({k: v for k, v in template.items() if k != "selection"}, 16)["selection"],
            "final",
        )
        for value, expected in (
            ("best_test", "best_test"),
            ("final", "final"),
            ("final only. Historical.", "final"),
        ):
            plan = classification_plan(dict(template, selection=value), len(CLASSES) * 4)
            self.assertEqual(plan["selection"], expected)
        with self.assertRaises(ValueError):
            classification_plan(dict(template, selection="best_train"), len(CLASSES) * 4)

    def test_only_all_defects_count_and_first_tie_wins(self):
        # Both epochs predict the holdout correctly. Only the second gets validation correct.
        for i, row in enumerate(self.rows):
            if row["split"] == "val":
                self.test[i] = self.test[i].roll(1, -1)
        self.step(1)
        self.assertEqual(self.history[0]["validation_correct"], HOLDOUT)
        for i, row in enumerate(self.rows):
            if row["split"] == "val":
                self.test[i] = self.test[i].roll(-1, -1)
        self.step(2)
        self.step(3)
        self.assertEqual(winning_epoch(self.history, self.selector.truth)["epoch"], 2)
        self.assertTrue(torch.equal(self.selector.weights["1.weight"], torch.eye(len(CLASSES)) * 2))
        self.history[2]["validation_correct"] -= 1
        with self.assertRaisesRegex(ValueError, "history mismatch"):
            winning_epoch(self.history, self.selector.truth)

    @patch("torch.cuda.max_memory_allocated", return_value=0)
    def test_resume_and_earlier_winner_replay(self, unused):
        self.step(1)
        self.step(-1)
        last = self.dest / "last.pt"
        state = dict(
            net=self.net.state_dict(), history=self.history, **self.selector.checkpoint(last, False)
        )
        torch.save(state, last)
        self.selector = BestEpoch(self.test, self.rows)
        self.selector.restore(torch.load(last, weights_only=True), last, False)
        self.step(-2)
        state = dict(
            net=self.net.state_dict(), history=self.history, **self.selector.checkpoint(last, True)
        )
        torch.save(state, last)
        self.selector.restore(state, last, True)
        export_classifier(
            self.net,
            self.dest,
            self.history,
            self.selector,
            self.test,
            self.rows,
            dict(method="fixture", seed=0),
        )
        result = read(self.dest / "result.json")
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(result["metrics"]["legacy"]["accuracy"], 1.0)
        self.assertLess(result["final_metrics"]["legacy"]["accuracy"], 1.0)
        self.assertFalse(
            np.array_equal(np.load(self.dest / "logits.npy"), np.load(self.dest / "final_logits.npy"))
        )
        metrics, diagnostic, pred = final_outputs(self.dest, result, self.rows)
        np.testing.assert_array_equal(pred, np.load(self.dest / "final_logits.npy").argmax(1))
        self.assertEqual((metrics, diagnostic), final_results(self.dest, result, self.rows))
        self.assertEqual(metrics["primary"]["n"], HOLDOUT)
        self.assertEqual(metrics["primary"]["accuracy"], 0.0)
        self.assertEqual(diagnostic["best_accuracy_48"], 1.0)
        self.assertEqual(diagnostic["best_minus_final"], 1.0)
        self.assertEqual(diagnostic["selected_epoch"], 1)
        atomic_json(self.dest / "test_rows.json", self.rows)
        with patch(
            "crisp_qwen.evaluation.zju.verify_classifier.check_input",
            return_value=self.dest / "test_rows.json",
        ):
            plan = dict(classes=CLASSES, steps_per_epoch=1)
            verify_winner(self.dest, self.dest, result, state, plan)
            with self.assertRaisesRegex(ValueError, "selected epoch"):
                verify_winner(self.dest, self.dest, dict(result, selected_epoch=3), state, plan)
            (self.dest / "best.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "weights"):
                verify_winner(self.dest, self.dest, result, state, plan)

    def test_report_distinguishes_selection_and_denominators(self):
        base = dict(
            method="a",
            seed=0,
            images=HOLDOUT,
            accuracy=0.5,
            selected_epoch=2,
            best_accuracy_48=0.75,
            final_accuracy_48=0.25,
            best_minus_final=0.5,
        )
        report(
            self.dest,
            [base, dict(base, seed=1, selected_epoch=4, best_accuracy_48=0.5, best_minus_final=0.25)],
        )
        stats = read(self.dest / "paired_summary.json")["a"]
        self.assertNotIn("selected_epoch", stats)
        self.assertEqual(stats["accuracy"]["mean"], 0.5)
        self.assertEqual(stats["best_minus_final"]["mean"], 0.375)
        self.assertAlmostEqual(stats["best_minus_final"]["sample_sd"], np.std([0.5, 0.25], ddof=1))
        text = (self.dest / "REPORT.md").read_text()
        self.assertIn("最高验证 Top-1", text)
        self.assertIn("定位每种子 36", text)
        self.assertIn("分类每种子 36", text)
        self.assertIn("37.50 ±", text)
        with self.assertRaisesRegex(ValueError, "Mixed selection"):
            report(self.dest, [base, dict(method="b", seed=1, images=HOLDOUT, accuracy=0.5)])

    @patch("torch.cuda.max_memory_allocated", return_value=0)
    def test_final_only_never_fabricates_a_peak(self, unused):
        (self.dest / "last.pt").write_bytes(b"state")
        export_classifier(
            self.net, self.dest, [], None, self.test, self.rows, dict(method="fixture", seed=0)
        )
        result = read(self.dest / "result.json")
        metrics, diagnostics = final_results(self.dest, result, self.rows)
        self.assertEqual(metrics["primary"]["n"], HOLDOUT)
        self.assertEqual(set(diagnostics), {"final_accuracy_48"})
        self.assertFalse((self.dest / "best.pt").exists())
        result["metrics"]["primary"]["correct"] += 1
        with self.assertRaisesRegex(ValueError, "Final primary"):
            final_results(self.dest, result, self.rows)
