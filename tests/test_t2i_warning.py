"""Protect mask distance, chronology, validation isolation and defect-level evaluation."""

import importlib.util
import unittest
import numpy as np


class DiversityTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("cv2") and importlib.util.find_spec("scipy"),
        "Requires the CRISP environment",
    )
    def test_shape_distance_drops_invalid_only_and_ignores_position_scale_and_rotation(self):
        from research.t2i.t2i_diversity import distances, summarize

        a = np.zeros((256, 256), bool)
        b = a.copy()
        a[12:44, 10:18] = True
        b[200:204, 83:99] = True
        c = np.zeros_like(a)
        c[12:44, 10:42] = True
        matrix = distances([a, b, None, c])
        self.assertEqual(matrix.shape, (4, 4))
        self.assertAlmostEqual(matrix[0, 1], 0.0)
        self.assertAlmostEqual(matrix[0, 3], 0.75)
        self.assertTrue(np.isnan(matrix[2]).all())
        self.assertTrue(np.allclose(matrix, matrix.T, equal_nan=True))
        scores = summarize(matrix)
        self.assertEqual(scores["pairs"], 3)
        self.assertAlmostEqual(scores["diversity"], 0.5)
        self.assertAlmostEqual(scores["near_pairs"], 1 / 3)
        self.assertRaises(ValueError, summarize, matrix[1:3, 1:3])

    def test_seed_resampling_preserves_both_pair_endpoints(self):
        from research.t2i.t2i_diversity import weighted_mean

        m = np.array([[np.nan, 0.5, 1], [0.5, np.nan, 0.7], [1, 0.7, np.nan]])
        values = weighted_mean(m, np.array([[1, 1, 1], [0, 2, 1], [2, 0, 1]]))
        np.testing.assert_allclose(values, [2.2 / 3, 0.7, 1])

    @unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("scipy"), "CRISP")
    def test_vanishing_normalized_mask_is_missing_not_diverse(self):
        from research.t2i.t2i_diversity import distances

        a = np.zeros((256, 256), bool)
        a[0, 0] = a[255, 255] = True
        b = np.ones((12, 12), bool)
        r = distances([a, b, b], 64)
        self.assertTrue(np.isnan(r[0]).all())
        self.assertEqual(r[1, 2], 0)


def sample(i, group, mode="main"):
    return dict(
        group=group,
        mode=mode,
        step=550 + i * 10,
        match=0.1 * (i % 5),
        diversity=0.45 + 0.015 * (i % 3),
        lar=[0.50 + j * 0.003 + i * 0.0001 * ((i + j) % 4) for j in range(6)],
    )


class ForecastTests(unittest.TestCase):
    def test_an_onset_has_a_separate_alert_time_and_is_not_counted_twice(self):
        from research.t2i.t2i_warning import examples

        points = [sample(i, "a") for i in range(6)]
        for p, m, d in zip(points, [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], [0.5, 0.5, 0.55, 0.5, 0.46, 0.48]):
            p.update(match=m, diversity=d)
        rows = examples(points)
        self.assertEqual([x["step"] for x in rows], [570, 580, 590])
        self.assertEqual([x["target"] for x in rows], [580, 590, 600])
        self.assertEqual([x["onset"] for x in rows], [1, 0, 0])
        self.assertEqual([x["joint"] for x in rows], [1, 1, 0])
        self.assertEqual([x["strict"] for x in rows], [1, 0, 0])
        self.assertIsNone(rows[-1]["far"])
        self.assertEqual(rows[0]["far"], 0)

    def test_editing_future_outcomes_cannot_change_features(self):
        from research.t2i.t2i_warning import examples

        seq = [sample(i, "a") for i in range(8)]
        a = examples(seq)
        seq[4].update(match=0.2, diversity=0.24, lar=[0.31] * 6)
        b = examples(seq)
        self.assertEqual([e["features"] for e in a[:2]], [e["features"] for e in b[:2]])
        with self.assertRaises(ValueError):
            examples([dict(p, loss=0.42) for p in seq])
        with self.assertRaises(ValueError):
            examples(seq[1:3] + seq[4:])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "CRISP")
    def test_no_test_defect_or_secondary_panel_in_fit(self):
        from research.t2i.t2i_warning import examples, fit_folds

        groups = ["a", "b", "c", "d"]
        rows = [
            e
            for g in groups
            for m in ["main", "check", "branch"]
            for e in examples([sample(i, g, m) for i in range(21)])
        ]
        a, models = fit_folds(rows)
        for row in rows:
            if row["group"] == "a" or row["mode"] != "main":
                row["onset"] = 1 - row["onset"]
        b, other = fit_folds(rows)
        self.assertEqual(models["a"], other["a"])
        self.assertEqual([r for r in a if r["group"] == "a"], [r for r in b if r["group"] == "a"])
        self.assertEqual(models["a"]["train"], ["b", "c", "d"])
        self.assertEqual(len({(r["group"], r["mode"], r["step"], r["rule"]) for r in a}), len(a))


class AssessmentTests(unittest.TestCase):
    def test_paired_bootstrap_does_not_invent_change_from_identical_draws(self):
        from research.t2i.t2i_warning_audit import paired

        hit = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
        mat = np.abs(hit[:, None] - hit[None, :])
        np.fill_diagonal(mat, np.nan)
        results = paired([hit, hit], [mat, mat], 500)
        self.assertEqual(results[1]["support"], 0)
        self.assertEqual(results[1]["lo_d"], 0)
        self.assertEqual(results[1]["hi_m"], 0)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "CRISP")
    def test_count_misses_and_no_alerts_without_treating_undefined_rates_as_zero(self):
        from research.t2i.t2i_warning_audit import evaluate

        records = [dict(group="a", onset=v, alert=0, score=float(s)) for s, v in enumerate([0, 0, 1])]
        q = evaluate(records, "onset")
        self.assertEqual(q["tp"], 0)
        self.assertEqual(q["events"], 1)
        self.assertIsNone(q["precision"])
        self.assertEqual(q["recall"], 0.0)
        self.assertEqual(q["auc"], 1.0)
        self.assertIsNone(evaluate(records[:2], "onset")["auc"])

    def test_locked_predictions_reject_tampering(self):
        import tempfile
        from pathlib import Path
        from research.t2i.t2i_warning_audit import check_lock
        from crisp_qwen.core.hashing import digest
        from crisp_qwen.core.io import atomic_json

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg = {}
            for k, path in [
                ("inputs", "inputs.json"),
                ("models", "models.json"),
                ("predictions", "predictions.csv"),
                ("series", "series.csv"),
            ]:
                (d / path).write_text("test")
                cfg[k] = digest(d / path)
            atomic_json(d / "lock.json", cfg)
            check_lock(d, d)
            (d / "predictions.csv").write_text("edited")
            with self.assertRaises(ValueError):
                check_lock(d, d)


class Resolution(unittest.TestCase):
    def test_canvas_scaling_preserves_sparse_foreground_at_all_input_sizes(self):
        from research.t2i.t2i_dense_score import standard_shape

        for h, w in [(256, 256), (97, 224), (512, 512)]:
            m = np.zeros((h, w), bool)
            m[1, 2] = m[h - 2, w - 2] = True
            shape = standard_shape(m)
            self.assertEqual(max(shape.shape), max(h, w))
            self.assertGreaterEqual(shape.sum(), 2)


class ViewerTests(unittest.TestCase):
    def test_no_value_is_displayed_for_unobserved_steps(self):
        from research.t2i.t2i_warning_view import attach

        row = dict(group="a", mode="main", step=600, match=0.55, diversity=0.33, loss=0.02)
        scored = dict(
            group="a",
            mode="main",
            step=600,
            target=610,
            rule="lar",
            score=0.7,
            cutoff=0.64,
            alert=1,
            onset=0,
            strict=0,
            material=0,
            joint=0,
        )
        out = attach([row], [scored])
        self.assertEqual(out["a"]["main"][600]["lar"]["alert"], 1)
        self.assertNotIn(610, out["a"]["main"])
        with self.assertRaises(ValueError):
            attach([row], [dict(scored, target=600)])
        with self.assertRaises(ValueError):
            attach([row], [scored, scored])


class RobustnessTests(unittest.TestCase):
    def test_deleting_one_seed_removes_all_its_pairs(self):
        from research.t2i.t2i_warning_stability import deletions

        mat = np.array([[np.nan, 0.1, 0.4], [0.1, np.nan, 0.7], [0.4, 0.7, np.nan]])
        m, d = deletions(np.array([1.0, 0.0, 0.5]), mat)
        np.testing.assert_allclose(m, [0.25, 0.75, 0.5])
        np.testing.assert_allclose(d, [0.7, 0.4, 0.1])

    def test_max_shift_is_joint_across_layers_not_one_shift_per_layer(self):
        from research.t2i.t2i_warning_stability import shift_max

        a = np.array([[1.0, 0.0], [0.0, 1.0]])
        b = np.array([[0.0, 1.0], [1.0, 0.0]])
        value, n, p = shift_max([a, b])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(value, 0.5)
        self.assertEqual(p, 1.0)


class DisplayIntegrity(unittest.TestCase):
    def test_modified_prediction_cannot_be_rendered(self):
        from research.t2i.t2i_warning_view import verified_decisions

        original = dict(
            group="x",
            mode="main",
            rule="lar",
            step="580",
            target="590",
            score=".68",
            cutoff=".65",
            alert="1",
        )
        row = dict(original, dm="0.03")
        self.assertEqual(verified_decisions([row], [original])[0]["alert"], 1)
        with self.assertRaises(ValueError):
            verified_decisions([dict(row, alert="0")], [original])
        with self.assertRaises(ValueError):
            verified_decisions([], [original])


class Eligibility(unittest.TestCase):
    def test_strict_risk_set_has_to_be_visible_at_issue_time(self):
        from research.t2i.t2i_warning_stability import eligible

        row = dict(at_risk=1, features={"masks": [0.1, 0.03, -0.1, 0.0]})
        self.assertTrue(eligible(row, "strict"))
        row["features"]["masks"][-1] = -0.01
        self.assertFalse(eligible(row, "strict"))
        self.assertTrue(eligible(row, "onset"))
