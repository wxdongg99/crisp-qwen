"""Controls for same-t alignment, shift direction, prospective use and paired spatial errors."""

import importlib.util
import unittest
import numpy as np

from research.t2i.t2i_phase_replay import spatial
from research.t2i.t2i_phase_checks import blank

SCIPY = importlib.util.find_spec("scipy") is not None
TORCH = importlib.util.find_spec("torch") is not None


class PhaseTests(unittest.TestCase):
    def test_rebound_persistence_and_right_boundary(self):
        from research.t2i.t2i_phase_stats import rebound
        from research.t2i.t2i_phase_geometry import divergence

        y = np.array([1.0, 1.03, 1.01, 1.04, 1.05, 1.03])
        self.assertEqual(rebound(y, 2, 0.02), (0, 3))
        self.assertEqual(rebound(y[:-1], 2, 0.02), (0, None))
        self.assertIsNone(divergence(y, np.ones_like(y), 2, 0.02))
        self.assertEqual(divergence(y, np.array([1.0, 1.0, 1.0, 0.97, 0.95, 0.96]), 2, 0.02), 3)

    def test_channel_order_and_differences(self):
        from research.t2i.t2i_phase_stats import CHANNELS, SIGMA, features, series

        names = [x + "_" + s for s in SIGMA for x in CHANNELS]
        a = np.broadcast_to(np.arange(len(names)), (28, 10, len(names)))
        data = dict(names=np.array(names), features=a)
        self.assertEqual(features(data, "625")[0, 0, CHANNELS.index("b21_v")], names.index("b21_v_625"))
        x = np.arange(11.0)[None, :]
        for h in (1, 3):
            pairs = series((x**2)[:, :, None], np.exp(x**2), h)
            np.testing.assert_allclose(pairs[2][0][:, :, 0], 2 * h * h)
            np.testing.assert_allclose(pairs[3][1], pairs[1][1][:, h:])
            np.testing.assert_allclose(pairs[4][1], pairs[1][1][:, 2 * h :])
            self.assertEqual(pairs[4][1].shape[1], 11 - 3 * h)

    def test_held_product_changes_neither_screen_nor_predictions(self):
        from research.t2i.t2i_phase_alert import estimate, windows

        rng = np.random.default_rng(4)
        x = rng.normal(size=(8, 9, 144))
        y = np.ones((8, 9))
        steps = np.arange(200, 1100, 100)
        a = windows(x, y, steps, 1)
        y[0, 3:] = 1.06
        x[0, 3:] = 1000
        b = windows(x, y, steps, 1)
        scores = []
        for group, s, ev, xx in (a, b):
            result, names = estimate(xx, ev, group != 0)
            held = (group == 0) & (s == 400)
            scores.append((names, [p[held].item() for p in result.values()]))
        self.assertEqual(scores[0], scores[1])
        self.assertFalse(a[2][0])
        self.assertTrue(b[2][0])

    def test_trigger_restores_only_seen_and_never_peeks(self):
        from research.t2i.t2i_phase_stop import decision, detail_window

        z = np.ones((6, 4, 10))
        train = z.copy()
        train[3:, :, 7] = 0.90
        change = detail_window(z, train, 1, 0.02)
        loss = np.array([2.0, 1.0, 1.2, 1.1, 0.8, 0.5])
        self.assertEqual(decision(loss, change), (1, 3, 1))
        self.assertEqual(decision(loss, change, 1, 2), (5, 5, 0))
        z[3:, :, 6] = 0.88
        self.assertFalse(detail_window(z, train, 1, 0.02).any())

    @unittest.skipUnless(SCIPY, "Requires the scientific evaluation environment")
    def test_time_order_control(self):
        from research.t2i.t2i_phase_stats import corr

        x = np.arange(9)[None, :, None] * np.ones((4, 9, 1))
        r, _, _ = corr(x, 1 + x[:, :, 0], np.zeros(4), repeats=19)
        self.assertTrue(np.isnan(r[0, 0]))


class SpatialTests(unittest.TestCase):
    def test_black_mask_frequency_split(self):
        x = np.ones((2, 256, 256))
        x[1, ::2] = 0
        np.testing.assert_allclose(blank(x), [1.0, 0.5])

    @unittest.skipUnless(TORCH, "Needs torch")
    def test_low_and_high_partition_energy_and_empty_prediction(self):
        import torch

        gt = torch.zeros(2, 256, 256, dtype=torch.bool)
        gt[:, 100:153, 20:80] = True
        x = gt.float()
        x[1] = 0
        result = spatial(x, gt)
        np.testing.assert_allclose(result[0, :3].numpy(), 1.0)
        np.testing.assert_allclose(result[0, 3:].numpy(), 0.0)
        np.testing.assert_allclose(result[1, :3].numpy(), 0.0)
        np.testing.assert_allclose(result[1, 3:].reshape(-1, 2).sum(1).numpy(), 1.0, atol=1e-5)
        np.testing.assert_allclose(result[1, 5].item(), blank(gt[1:].numpy())[0], atol=1e-5)
