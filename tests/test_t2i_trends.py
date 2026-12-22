"""Fair comparisons of causal warning windows and retrospective joint turns."""

import unittest
import numpy as np
from research.t2i.t2i_warning import inputs


def example(i):
    return dict(
        group="widget/cut",
        mode="main",
        step=550 + 10 * i,
        match=(i % 5) * 0.125,
        diversity=0.8 - 0.01 * (i % 4),
        lar=[0.5 + i * j * 0.0001 for j in range(6)],
    )


class Trends(unittest.TestCase):
    def test_slope_is_per_ten_steps_and_uses_intermediate_values(self):
        from research.t2i.t2i_trends import slope

        self.assertAlmostEqual(slope([1, 2, 3, 4]), 1)
        self.assertAlmostEqual(slope([0, 1, 0, 0]), -0.1)
        np.testing.assert_allclose(slope([[1, 1], [2, 4], [3, 7], [4, 10]]), [1, 3])

    def test_no_future_input_and_10_step_reference(self):
        from research.t2i.t2i_trends import series

        seq = [example(i) for i in range(21)]
        a = series(seq, 10, 50)
        self.assertEqual([r["step"] for r in a], list(range(610, 741, 10)))
        self.assertEqual(a[0]["features"], inputs(seq[4:7]))
        for w in [10, 30, 50]:
            b = series(seq, w, 50)
            changed = seq[:7] + [dict(q, match=0.90, diversity=0.75, lar=[0] * 6) for q in seq[7:]]
            c = series(changed, w, 50)
            self.assertEqual(b[0]["features"], c[0]["features"])
            self.assertEqual([r["onset"] for r in b], [r["onset"] for r in a])
            self.assertEqual(b[0]["target"], 620)
        with self.assertRaises(ValueError):
            series([dict(x, loss=1) for x in seq], 30, 50)
        self.assertEqual(len(series(seq[:11], 50, 50)), 4)

    def test_joint_turn_is_not_visible_until_confirmed(self):
        from research.t2i.t2i_trends import turning_points

        seq = [
            dict(
                step=600 + 10 * i,
                match=0.61 + 0.002 * i,
                diversity=0.8 - 0.02 * abs(i - 3),
                loss=0.01 + 0.0002 * abs(i - 3),
            )
            for i in range(7)
        ]
        self.assertEqual(turning_points(seq[:-1], 30), [])
        (event,) = turning_points(seq, 30)
        self.assertEqual((event["step"], event["known"]), (630, 660))
        self.assertTrue(event["joint"] and event["stable"] and event["stable_after"])
        seq[2]["match"] = 0.43
        self.assertFalse(turning_points(seq, 30)[0]["stable"])

    def test_one_deteriorating_signal_does_not_define_a_joint_turn(self):
        from research.t2i.t2i_trends import turning_points

        seq = [
            dict(step=600 + 10 * i, match=0.5, diversity=0.7 + 0.01 * i, loss=0.001 * (1 + abs(i - 5)))
            for i in range(11)
        ]
        (event,) = turning_points(seq, 50)
        self.assertFalse(event["joint"])
        self.assertFalse(event["worse"])

    def test_confirmation_cannot_access_future_alarms(self):
        from research.t2i.t2i_trend_checks import confirmed

        signal = [1, 1, 0, 1, 1, 1, 1]
        self.assertEqual(confirmed(signal, 3), [False, False, False, True, True])
        self.assertEqual(confirmed(signal, 5), [False, False, False])
        self.assertEqual(confirmed(signal[:6], 3), confirmed(signal, 3)[:4])
        self.assertEqual(confirmed(signal, 3, majority=True), [True] * 5)

    def test_joint_reliability_pairs_times_on_the_same_seed_axis(self):
        from research.t2i.t2i_trend_checks import reliability

        phase = np.arange(-3, 4, dtype=float)
        loss = np.repeat((0.01 + 0.001 * abs(phase))[:, None], 27, axis=1)
        d = np.repeat((0.9 - 0.02 * abs(phase))[:, None], 24, axis=1)
        m = np.full((7, 24), 0.6)
        result = reliability(m, d, loss, 3)
        self.assertEqual(result["joint_support"], 1)
        self.assertEqual(result["plateau_support"], 1)
        self.assertEqual(reliability(m, d, -loss, 3)["joint_support"], 0)

    def test_vote_uses_current_and_past_flags_and_matches_same_dates(self):
        from research.t2i.t2i_trend_checks import flag_rows

        seq = [
            dict(
                alert=i % 2,
                step=570 + 10 * i,
                target=580 + 10 * i,
                onset=0,
                strict=0,
                material=0,
                at_risk=1,
            )
            for i in range(8)
        ]
        rows = flag_rows(seq, 3, True)
        self.assertEqual([r["step"] for r in rows], list(range(590, 650, 10)))
        self.assertEqual([r["alert"] for r in rows], [0, 1, 0, 1, 0, 1])
        self.assertEqual(flag_rows(seq[:6], 3, True), rows[:4])

    def test_joint_bootstrap_pairs_filters_with_identical_labels(self):
        from research.t2i.t2i_trend_checks import vote_effect

        labels = np.array([[1, 0, 1, 0], [1, 1, 0, 1]])
        hit, false = vote_effect(labels, [1, 1, 0, 0], [0, 1, 1, 0])
        np.testing.assert_array_equal(hit, [0, -1])
        np.testing.assert_array_equal(false, [0, 1])

    def test_fixed_quota_splits_ties(self):
        from research.t2i.t2i_trends import quota

        rows = [dict(score=x, onset=y) for x, y in [(0.9, 1), (0.8, 1), (0.8, 0), (0.1, 0)]]
        self.assertEqual(quota(rows, 2), 1.5)
        self.assertEqual(quota(rows, 0), 0)

    def test_template_dashboard_denominators_and_sources(self):
        from research.t2i.t2i_trend_view import check_decisions

        a = [dict(group="a", step=610, window=w, alert=1, onset=1) for w in (10, 30, 50)]
        check_decisions(a)
        with self.assertRaises(ValueError):
            check_decisions(a[:-1])
        with self.assertRaises(ValueError):
            check_decisions(a + [a[0]])
        with self.assertRaises(ValueError):
            check_decisions(a[:2] + [dict(a[2], onset=0)])
