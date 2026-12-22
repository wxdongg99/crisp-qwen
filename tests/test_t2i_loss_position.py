"""A held-out product supplies only training probe prefixes at prediction time."""

import unittest
import numpy as np
from research.t2i.t2i_loss_position import causal, fit, predict, screen, first_crossing


class ForecastTests(unittest.TestCase):
    def test_first_crossing_keeps_first_and_defaults_to_last(self):
        test = np.array([[0.5, 0.8, 0.2], [0.2, 0.49, 0.1], [0.1, 0.6, 0.2]])
        self.assertEqual(first_crossing(test).tolist(), [0, 2, 1])

    def test_prefix_cannot_see_future_or_heldout_targets(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(16, 10, 5))
        x[:, 0, 1] = np.nan
        y = rng.uniform(0.02, 0.03, (12, 9))
        products = np.repeat(["a", "b", "c"], 4)
        X, labels = causal(x, ["early_q", "late_o", "cos", "ba_rank", "norm"])
        self.assertEqual(X.shape, (16, 9, 20))
        for filtering in [False, True]:
            model = fit(X[:12], y, products, np.arange(X.shape[2]), filtering)
            ref = predict(model, X[12:])
            z = x.copy()
            z[12:, 6:] = 10000
            changed = causal(z, ["early_q", "late_o", "cos", "ba_rank", "norm"])[0]
            np.testing.assert_allclose(ref[:, :5], predict(model, changed[12:])[:, :5])
            self.assertTrue(np.isfinite(ref).all())

    def test_screen_skips_constants_and_duplicates(self):
        y = np.tile([0.0, 0.0, 1.0, 1.0], 3)[:, None] * np.ones((12, 9))
        x = np.stack([y, y, np.ones_like(y)], axis=-1)
        ids, _ = screen(x, y, np.repeat(["a", "b", "c"], 4))
        self.assertEqual(ids, [0])


class LossDiagnostics(unittest.TestCase):
    def test_same_signal_has_no_incremental_value_if_only_the_step_matters(self):
        from research.t2i.t2i_loss_position import adjusted

        x = np.tile(np.arange(7.0), (5, 1))
        self.assertEqual(adjusted(x[:, :, None], x)[0], 0)
        y = x + np.arange(5)[:, None]
        self.assertAlmostEqual(adjusted(y[:, :, None], y)[0], 1)

    def test_directions_exclude_edges_and_do_not_use_missing_intervals(self):
        from research.t2i.t2i_loss_events import slopes, window_summary

        a, b = slopes(np.array([3.0, 2.0, 1.0, 2.0, 3.0]), 2)
        self.assertEqual((a[0], b[0]), (-2.0, 2.0))
        loss = np.array([[3.0, 2.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
        result, detail = window_summary(
            ["a", "b"], loss[:, :, None], loss, ["probe"], np.arange(5) * 10, 1
        )
        self.assertEqual((result[0]["trough"], result[0]["n"], detail[0]["group"]), (1, 1, "a"))

    def test_image_resampling_keeps_noise_and_time_together(self):
        from research.t2i.t2i_loss_events import bootstrap

        values = np.array([[1.0, 1.0, 9.0], [9.0, 9.0, 1.0]])
        m = np.repeat(values[:, :, None], 4, axis=2)
        result, _, _ = bootstrap(m, np.array([200, 300]), 200)
        self.assertEqual(result["exact"], 20)
        self.assertEqual(result["within100"], 27)

    def test_permutation_reassigns_whole_curves_within_product(self):
        try:
            __import__("scipy")
        except ImportError:
            self.skipTest("Requires scientific evaluation environment")
        from research.t2i.t2i_loss_signals import test_panel

        gen = np.random.default_rng(510)
        y = gen.uniform(size=(8, 9))
        x = np.stack([y, np.ones_like(y)], axis=2)
        cor, agree, p, _ = test_panel(x, y, np.repeat(["a", "b"], 4), repeats=99)
        self.assertAlmostEqual(cor[0, 0], 1.0)
        self.assertEqual(agree[0, 0], 2)
        self.assertTrue(np.isnan(p[:, 1]).all())

    def test_recheck_keeps_target_noise_separate(self):
        try:
            __import__("scipy")
        except ImportError:
            self.skipTest("Requires scientific evaluation environment")
        from research.t2i.t2i_loss_recheck import noise_folds

        x = np.ones((1, 9, 4, 3, 4))
        x[0, 0, 0] = 0
        x[0, 2, 1:] = 0.1
        row = noise_folds(x, ["a"])[0]
        self.assertEqual((row["same"], row["other"]), (200, 400))

    def test_multiple_noise_draws_keep_test_seeds_and_images_disjoint(self):
        try:
            __import__("scipy")
        except ImportError:
            self.skipTest("Requires scientific evaluation environment")
        from research.t2i.t2i_loss_recheck import budgets

        x = np.ones((1, 9, 4, 3, 4))
        for j in range(4):
            x[0, j, j] = 0.2
        rows = budgets(x, ["test"])
        self.assertEqual([v["splits"] for v in rows], [4, 12, 12, 4, 12, 36, 36, 12])
        self.assertTrue(all(v["hit_pct"] == 0 for v in rows if v["seeds"] > 0))
        y = np.ones_like(x)
        for j in range(3):
            y[0, j, :, j] = 0.2
        out = budgets(y, ["test"])
        self.assertTrue(all(v["hit_pct"] == 0 for v in out if v["held_out"] == "noise_and_image"))
