"""Algebraic controls for actual-step exclusion, elapsed cost, voting, and the validation firewall."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.t2i.t2i_gain_bank import windows, batches
from research.t2i.t2i_gain_select import (
    paired,
    window,
    statistics,
    triggers,
    samples,
    choose,
    candidates,
    PRIMARY,
)
from research.t2i.t2i_gain_review import verify, check_record


def event(end, own=0.2, cross=0.1, batch=0.1):
    a = np.ones((4, 3, 4)) * 5.0
    b = a.copy()
    b[:, :2] *= 1.0 - np.asarray(own)[:, None, :] if np.ndim(own) == 2 else 1.0 - np.asarray(own)
    b[:, 2] = a[:, 2] * (1.0 - np.asarray(cross))
    return dict(
        before=a, after=b, used=[0, 1], batch_before=1.0, batch_after=1.0 - batch, end=end, step=end
    )


class Gain(unittest.TestCase):
    def test_indices_and_recent_valid_step(self):
        self.assertEqual(batches(60, 23), batches(60, 23))
        self.assertNotEqual(batches(60, 23), batches(60, 47))
        for n in (56, 60, 84):
            seq = batches(n, 47)
            self.assertEqual(sorted(sum(seq[: n // 4], [])), list(range(n)))
        # IDs 0 and 1 are two repeats of one source. All three sources are used in the second batch.
        valid = [0, 1, 2, 3]
        all_ids = [0, 1, 3, 4]
        order = [valid] * 9 + [all_ids] * 11 + [valid] * 10
        self.assertEqual(windows(order, [0, 0, 0, 1, 2], 3, 10), {9: 10, 30: 30})

    def test_unique_sources_and_matched_draws(self):
        e = event(200)
        # Sources have different loss scales. Take the ratio of means.
        e["before"][:, 0] = 15
        e["after"][:, 0] = 15
        own, x, batch = paired(e, 3)
        np.testing.assert_allclose(own, 0.05)
        np.testing.assert_allclose(x, 0.1)
        self.assertAlmostEqual(batch, 0.1)
        e["used"] = [0, 1, 2]
        with self.assertRaises(ValueError):
            paired(e, 3)
        e["used"] = [0, 1, 0]
        with self.assertRaises(ValueError):
            paired(e, 3)

    def test_ratio_sign_and_zero(self):
        q = statistics(window([event(200, 0.0, 0.0)], 3))
        self.assertEqual(q["ratio"], 0.0)
        self.assertIsNone(q["raw"])
        q = statistics(window([event(200, 0.2, -0.1)], 3))
        self.assertAlmostEqual(q["raw"], -0.5)
        self.assertAlmostEqual(q["ratio"], -1 / 3)
        self.assertEqual(q["neg"], 4)
        self.assertFalse(triggers(window([event(200, 0.2, -0.1, -0.1)], 3))[PRIMARY])

    def test_divergence_and_vote_threshold(self):
        # Low noise improves strongly, high noise regresses. Positive mean ratio alone misses it.
        x = np.full((4, 4), 0.3)
        x[:3, :2] = -0.01
        w = window([event(200, 0.2, x)], 3)
        self.assertTrue((w["mean"] > 0).all())
        self.assertTrue(triggers(w)[PRIMARY])
        self.assertFalse(triggers(w)["ratio"])
        self.assertTrue(triggers(w)["first_two"])
        self.assertFalse(triggers(w)["last_two"])
        self.assertAlmostEqual(statistics(w)["agree"], 1.0)
        x[2] = 0.3
        self.assertFalse(triggers(window([event(200, 0.2, x)], 3))[PRIMARY])

    def test_time_alignment_and_seed_agreement(self):
        e = [event(s) for s in range(10, 1001, 10)]
        self.assertEqual([x["step"] for x in samples(e, 200, 100, 100)], [150, 200])
        self.assertEqual([x["step"] for x in samples(e, 200, 30, 10)], [180, 190, 200])
        self.assertEqual([x["step"] for x in samples(e, 200, 50, 10)], list(range(160, 201, 10)))
        x = np.ones((4, 4)) * 0.1
        x[:2] *= -1
        self.assertAlmostEqual(statistics(window([event(200, 0.2, x)], 3))["agree"], 1 / 3)

    def test_causal_and_no_label_use(self):
        self.assertEqual(choose({200: True, 400: True}, 100), (1000, 1000, False))
        self.assertEqual(choose({200: True, 300: True, 400: False}, 100), (200, 300, True))
        e = [event(s, 0.25, -0.2) for s in range(50, 1001, 50)]
        _, _, a = candidates(e, 3, 100, 100, {})
        self.assertEqual(len(a), 19)
        self.assertEqual(a[PRIMARY], (200, 300, True))
        self.assertEqual(a["sparse"], (200, 200, True))
        for i, row in enumerate(e):
            row.update(validation_loss=1 + i, accuracy=i)
        self.assertEqual(a, candidates(e, 3, 100, 100, {})[2])
        for z in e[6:]:
            z["after"] = z["before"] * 0.7
        self.assertEqual(a[PRIMARY], candidates(e, 3, 100, 100, {})[2][PRIMARY])

    def test_validation_needs_seal_and_record_binding(self):
        with tempfile.TemporaryDirectory() as p:
            with self.assertRaises(FileNotFoundError):
                verify(Path(p))
        r = dict(identity={"weight": "A"}, loss=np.ones((4, 3, 4)))
        with self.assertRaises(ValueError):
            check_record(r, dict(weight="B"))
        r["loss"][2, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            check_record(r, dict(weight="A"))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Scoring environment")
    def test_ninety_percent_requires_26_classes(self):
        from research.t2i.t2i_gain_score import aggregate

        def status(fail):
            rows = [
                dict(
                    panel="main",
                    seed=23,
                    method="test",
                    group="a/" + str(i),
                    selected=200,
                    cost=300,
                    alarm=1,
                    vs500=0,
                    vsLAR=0,
                    mse=0.5,
                    excess=6.0 if i < fail else 0.0,
                    error=0,
                )
                for i in range(28)
            ]
            return next(q["meets"] for q in aggregate(rows) if q["scope"] == "main")

        self.assertEqual(status(2), 1)
        self.assertEqual(status(3), 0)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Analysis environment")
    def test_directional_agreement_does_not_treat_constant_votes_as_informative(self):
        from research.t2i.t2i_gain_analysis import signs

        unanimous = signs(np.ones((3, 4)))
        self.assertEqual(unanimous["agreement"], 1.0)
        self.assertIsNone(unanimous["kappa"])
        half = signs(np.array([[1.0, 1.0, -1.0, -1.0], [-2.0, -2.0, 2.0, 2.0]]))
        self.assertAlmostEqual(half["agreement"], 1 / 3)
        self.assertAlmostEqual(half["kappa"], -1 / 3)
        self.assertEqual(half["halves"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Analysis environment")
    def test_matched_budget_uses_each_products_own_candidates(self):
        from research.t2i.t2i_gain_analysis import assignment

        rows = []
        reference = {}
        for group, s in [("x/a", 200), ("x/b", 400), ("y/a", 600)]:
            rows.append(
                dict(panel="main", group=group, seed=23, selected=s, method="a", excess=0.0, minimum=1.0)
            )
            for when in (200, 400, 600):
                reference[23, group, when] = dict(mse=1 if when == s else 2)
        q = list(assignment(rows, reference))[0]
        self.assertEqual(q["actual"], 0.0)
        self.assertAlmostEqual(q["advantage"], 100 / 3)

    def test_stepped_history_and_empty_bins(self):
        e = [event(s) for s in (190, 200, 350, 400)]
        a, b, decisions = candidates(e, 3, 100, 100, {})
        self.assertEqual([v["step"] for v in a], [200, 400])
        self.assertEqual(len(b), 8)
        self.assertEqual(decisions[PRIMARY], (1000, 1000, False))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "Analysis environment")
    def test_normalized_scale_control_uses_all_recipients_in_the_cycle(self):
        from research.t2i.t2i_gain_controls import intervention

        trial = np.tile(
            np.array([[2.0, 5.0, 1.0, 0.1], [4.0, 7.0, 3.0, 0.1], [6.0, 3.0, 5.0, 0.1]]), (4, 1, 1)
        )
        got = intervention(trial)
        self.assertAlmostEqual(got["own"], 0.25)
        self.assertAlmostEqual(got["cross"], -0.25)
        self.assertAlmostEqual(got["ratio"], -0.5)
        self.assertAlmostEqual(got["raw"], -1.0)
