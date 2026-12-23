import importlib.util
import unittest
import numpy as np


class SpecialistTests(unittest.TestCase):
    def test_all_reachable_integer_timesteps(self):
        from research.t2i.t2i_specialists import restrict

        for arm, first, last in (
            ("E", 1, 249),
            ("F", 1, 374),
            ("G", 1, 499),
            ("high", 500, 1000),
            ("low", 1, 499),
        ):
            n = last - first + 1
            u = np.r_[np.arange(n, dtype=np.float32) / n + 0.25 / n, np.float32(0.99999994)]
            idx = (1000 * restrict(u, arm)).astype(int)
            np.testing.assert_array_equal(1000 - idx[:-1], np.arange(last, first - 1, -1))
            self.assertEqual(1000 - idx[-1], first)

    def test_boundaries_switch_exactly(self):
        from research.t2i.t2i_specialists import route

        self.assertEqual(
            [route("E", t) for t in (125, 249, 250, 375, 875)], ["E", "E", "base", "base", "base"]
        )
        self.assertEqual([route("H", t) for t in (125, 499, 500, 875)], ["low", "low", "high", "high"])

    def test_routed_loss_uses_true_noise_order_and_preserves_repeats(self):
        from research.t2i.t2i_specialist_loss import TIMES, routed

        self.assertEqual(TIMES, (875, 625, 375, 125))
        x = np.arange(48).reshape(4, 3, 4)
        scores = dict(base=x, E=x + 100, high=x + 200, low=x + 300)
        np.testing.assert_array_equal(routed(scores, "E"), x + [0, 0, 0, 100])
        np.testing.assert_array_equal(routed(scores, "H"), x + [200, 200, 300, 300])
        scores.update(F=x + 400, G=x + 500)
        np.testing.assert_array_equal(routed(scores, "F"), x + [0, 0, 0, 400])
        np.testing.assert_array_equal(routed(scores, "G"), x + [0, 0, 500, 500])
        with self.assertRaises(ValueError):
            routed(scores, "C")

    def test_two_new_splits_on_shifted_grid(self):
        from research.t2i.t2i_specialist_render import cuts
        from research.t2i.t2i_specialists import ARMS, route

        grid = np.r_[
            np.linspace(1000, 510, 25),
            np.linspace(490, 400, 4),
            np.linspace(370, 260, 4),
            np.linspace(240, 20, 7),
        ]
        self.assertEqual(cuts(grid, "FG"), dict(F=29, G=25))
        self.assertEqual(cuts(grid), dict(E=33, H=25))
        with self.assertRaises(ValueError):
            cuts(grid[::-1], "FG")
        for arm, t in (("F", 375), ("G", 500)):
            self.assertEqual(ARMS[arm], (1, t - 1, 300, 800))
            self.assertEqual((route(arm, t - 1), route(arm, t)), (arm, "base"))

    def test_midpoint_is_held_out_of_primary_score(self):
        from research.t2i.t2i_specialist_loss import check_probe, PROBE_ROUTES, PROBE, TIMES

        self.assertEqual(PROBE_ROUTES, dict(A="base", B="800", C="800", E="base", F="F", G="G", H="low"))
        self.assertEqual(PROBE, (875, 625, 312, 125))
        self.assertEqual(TIMES, (875, 625, 375, 125))
        old = np.ones((4, 3, 4))
        replay = old.copy()
        replay[..., 2] = 4
        check_probe(replay, old)
        replay[0, 0, 0] += 0.0001
        with self.assertRaises(ValueError):
            check_probe(replay, old)

    def test_held_image_cannot_change_the_choice_for_its_fold(self):
        from research.t2i.t2i_specialist_loss import leave_image_out

        scores = dict(C=np.ones((4, 3, 4)), F=np.full((4, 3, 4), 0.5))
        scores["F"][:, 0, :] = 10
        q = leave_image_out("p/a", scores)
        self.assertEqual((q["best"], q["omit_1"], q["omit_2"], q["omit_3"]), ("C", "F", "C", "C"))
        self.assertEqual(q["held"], 4.0)
        self.assertEqual(q["stable"], 0)

    def test_total_mse_weights_each_defect_not_each_product(self):
        from research.t2i.t2i_specialist_loss import SEEDS, rankings

        rows = []
        for name, f in [("one/a", 1), ("one/b", 1), ("two/c", 6)]:
            for arm, s in [("C", 3), ("F", f)]:
                rows.append(dict(group=name, arm=arm, loss=s, **{f"draw{seed}": s for seed in SEEDS}))
        ranks, checks = rankings(rows)
        self.assertEqual(ranks[0]["arm"], "F")
        self.assertEqual(ranks[0]["lower_C"], 2)
        self.assertAlmostEqual(ranks[0]["loss"], 8 / 3)
        self.assertEqual({s["scope"]: s["best"] for s in checks}["omit_one"], "C")
        with self.assertRaises(ValueError):
            rankings(rows[:-1])
        with self.assertRaises(ValueError):
            rankings([*rows, rows[0]])
        rows[0]["loss"] += 0.01
        with self.assertRaises(ValueError):
            rankings(rows)

    def test_shifted_cuts_and_budget(self):
        from research.t2i.t2i_specialist_render import cuts
        from research.t2i.t2i_specialists import ARMS

        times = [*range(980, 499, -20), *range(490, 249, -31), *range(246, 0, -36)]
        self.assertEqual(cuts(times), dict(E=33, H=25))
        with self.assertRaises(ValueError):
            cuts(np.linspace(1000, 25, 40))
        self.assertEqual(ARMS["E"][2:], (300, 800))
        self.assertEqual([ARMS[a][2:] for a in ("high", "low")], [(0, 300), (0, 500)])

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("cv2", "scipy")), "Needs mask metrics")
    def test_preview_rejects_empty_and_tracks_vector_motion(self):
        from research.t2i.t2i_specialist_table import displacement

        a = np.zeros((32, 32), dtype=bool)
        a[11:15, 11:15] = True
        b = np.roll(a, 5, axis=0)
        self.assertIsNone(displacement(a, a & False, a, b))
        q = displacement(a, b, b, a)
        self.assertEqual((q["pre_px"], q["final_px"], q["residual_px"]), (5, 5, 10))
        self.assertEqual((q["c_iou"], q["pre_iou"]), (0, 0))
        aligned = displacement(a, b, a, b)
        self.assertEqual((aligned["residual_px"], aligned["h_iou"]), (0, 1))

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("cv2", "scipy")), "Needs mask metrics")
    def test_discrete_time_alignment_checks_samples_and_noise_bins(self):
        from research.t2i.t2i_specialist_table import matched_draws

        tracks = {k: [dict(t=[n, 1], indices=[4, 5])] for k, n in zip("EFG", [249, 374, 499])}
        matched_draws(tracks)
        tracks["G"][0]["indices"].reverse()
        with self.assertRaises(ValueError):
            matched_draws(tracks)
        tracks["G"][0]["indices"].reverse()
        tracks["F"][0]["t"][0] = 1
        with self.assertRaises(ValueError):
            matched_draws(tracks)
