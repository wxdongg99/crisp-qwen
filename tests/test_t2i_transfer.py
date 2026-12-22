"""The held-out transfer evaluator must not learn a new threshold or use post-hoc loss to stop."""

import tempfile
import unittest
from pathlib import Path

from research.t2i.t2i_transfer import (
    STEPS,
    confirmation_pairs,
    decide,
    decisions,
    evaluate,
    freeze,
    summarize,
)
from crisp_qwen.core.io import write_csv


def stream():
    # Rank stabilizes by step 300. Correlation hits 0.98 twice, then drops.
    return [
        dict(
            group="part/scratch",
            step=s,
            fg_tokens=48,
            lar=0.62,
            fg_lar=0.63,
            rank=8.0,
            clean_rank=5.0,
            correlation=None if s < 200 else (0.981 if s in (500, 600) else 0.9),
            clean_rank_signal=int(s == 300),
            correlation_signal=int(s == 600),
            joint_signal=int(s == 600),
        )
        for s in STEPS
    ]


def observation(s):
    return dict(
        group="part/scratch",
        step=s,
        dataset="test",
        seed=1,
        n=64,
        valid=64,
        exact=0,
        copies=0,
        duplicates=0,
        near=5,
        valid_rate=1.0,
        shape=0.55,
        fresh=0.45,
        area_fit=0.5,
        w1_pp=0.33,
        val_loss=0.001 * s,
    )


class TransferTests(unittest.TestCase):
    def test_replay_and_right_censoring(self):
        items = {r["method"]: r for r in decide(stream())}
        self.assertEqual(items["clean_rank"]["step"], 300)
        self.assertEqual(items["correlation"]["step"], 600)
        self.assertEqual(items["decline"]["step"], 1000)
        self.assertFalse(items["decline"]["triggered"])
        rows = stream()
        for r in rows:
            if r["step"] >= 200:
                r.update(
                    correlation=0.99 if r["step"] >= 900 else 0.9,
                    correlation_signal=int(r["step"] == 1000),
                    joint_signal=int(r["step"] == 1000),
                )
        last = decide(rows)[1]
        self.assertEqual((last["triggered"], last["early"]), (1, 0))

    def test_loss_injection_or_missing_stage_fails_closed(self):
        rows = stream()
        with self.assertRaisesRegex(ValueError, "checkpoints"):
            decide(rows[:-1])
        rows[1]["val_loss"] = 0.0
        with self.assertRaisesRegex(ValueError, "Unexpected field"):
            decide(rows)
        rows = stream()
        rows[3]["clean_rank_signal"] = 0
        with self.assertRaisesRegex(ValueError, "flag"):
            decide(rows)

    def test_freeze_refuses_validation_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "part/scratch"
            (root / key).mkdir(parents=True)
            write_csv(root / key / "alignment.csv", stream())
            leak = root / key / "validation.csv"
            leak.touch()
            with self.assertRaisesRegex(ValueError, "validation log"):
                freeze(root, [key], root / "locked")
            leak.unlink()
            freeze(root, [key], root / "locked")
            plans = decisions(root / "locked")
            self.assertEqual(confirmation_pairs(plans), [(key, s) for s in (300, 500, 600, 1000)])
            (root / "locked/stops.csv").write_text("other")
            with self.assertRaisesRegex(ValueError, "lock"):
                decisions(root / "locked")

    def test_loss_only_changes_retrospective_annotations(self):
        plans = {"part/scratch": {"clean_rank": 300, "correlation": 600}}
        outcomes = [observation(s) for s in STEPS[2:]]
        first = evaluate(plans, outcomes)
        for r in outcomes:
            r["val_loss"] = 1 / r["val_loss"]
        other = evaluate(plans, outcomes)
        self.assertNotEqual(first[0]["min_step"], other[0]["min_step"])
        for a, b in zip(first, other):
            for k in ("method", "step", "quality", "shape"):
                self.assertEqual(a[k], b[k])
        confirmations = [observation(s) for _, s in confirmation_pairs(plans)]
        for r in confirmations:
            del r["val_loss"]
        table = summarize(evaluate(plans, confirmations, confirmation=True))
        self.assertTrue(all("val_loss" not in r for r in table))
        with self.assertRaisesRegex(ValueError, "Missing"):
            evaluate(plans, confirmations[:-1], confirmation=True)
