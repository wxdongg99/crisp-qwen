import importlib.util
import unittest
import numpy as np


class SpecialistTests(unittest.TestCase):
    def test_all_reachable_integer_timesteps(self):
        from research.t2i.t2i_specialists import restrict

        for arm, first, last in (("E", 1, 249), ("high", 500, 1000), ("low", 1, 499)):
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
        with self.assertRaises(ValueError):
            routed(scores, "C")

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
