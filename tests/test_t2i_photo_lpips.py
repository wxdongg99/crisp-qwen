"""Intra-cluster photo diversity: anchor ties, cap, weighting and LPIPS acceleration."""

from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from research.t2i.t2i_photo_lpips import clusters, ic_lpips, matrix, rgb


class PhotoTests(unittest.TestCase):
    def test_last_anchor_wins_ties_and_no_singletons(self):
        self.assertEqual(clusters([[1, 0.3, 0.3], [0.5, 0.1, 0.9]]).tolist(), [2, 1])
        with self.assertRaises(ValueError):
            ic_lpips(np.zeros((2, 2)), [0, 1], 2)
        with self.assertRaises(ValueError):
            clusters([[0, np.nan]])

    def test_equal_cluster_weight_and_empty_members(self):
        d = np.abs(np.subtract.outer([0.0, 1.0, 2.0, 4.0, 10.0, 11.0], [0.0, 1.0, 2.0, 4.0, 10.0, 11.0]))
        x = ic_lpips(d, [0, 0, 0, 1, 1, 3], 4)
        self.assertEqual(x["sizes"], [3, 2, 0, 1])
        self.assertEqual(x["active"], 2)
        self.assertEqual(x["pairs"], 4)
        self.assertAlmostEqual(x["score"], (4 / 3 + 6) / 2)

    def test_cap_expectation_and_replay(self):
        d = np.abs(np.subtract.outer(np.arange(6), np.arange(6)))
        expected = mean(
            mean(float(d[i, j]) for i, j in combinations(t, 2)) for t in combinations(range(6), 3)
        )
        self.assertAlmostEqual(ic_lpips(d, [0] * 6, 1, cap=3)["score"], expected)

        def replay():
            return ic_lpips(d, [0] * 6, 1, cap=3, seed=7)

        self.assertEqual(replay()["pairs"], 3)
        self.assertEqual(replay(), replay())
        with self.assertRaises(ValueError):
            ic_lpips(d, [0] * 5, 1)

    def test_rgb_does_not_composite_alpha(self):
        with TemporaryDirectory() as base:
            photo = Path(base) / "render.png"
            Image.new("RGBA", (13, 23), (2, 78, 159, 0)).save(photo)
            pixels = rgb(photo)
            self.assertEqual(pixels.shape, (256, 256, 3))
            self.assertTrue((pixels == [2, 78, 159]).all())

    @unittest.skipUnless(find_spec("torch") and find_spec("lpips"), "Metric environment required")
    def test_blocked_matrix_matches_weighted_distances(self):
        import torch
        from torch import nn
        import lpips

        class Tiny(nn.Module):
            version = "0.1"
            pnet_type = "vgg"
            lpips = True
            spatial = False

            def __init__(self):
                super().__init__()
                self.lins = nn.ModuleList([nn.Conv2d(3, 1, 1, bias=False)])
                with torch.no_grad():
                    self.lins[0].weight.copy_(torch.tensor([0.1, 0.2, 0.4]).reshape(1, 3, 1, 1))
                self.scaling_layer = nn.Identity()

            def net(self, x):
                return [x[:, :, :3, :4]]

        sample = np.random.default_rng(1).integers(0, 256, (5, 256, 256, 3), dtype=np.uint8)
        model = Tiny().eval()
        score = matrix(model, sample, batch=2, block=7)
        x = torch.from_numpy(sample).float().permute(0, 3, 1, 2) / 255 * 2 - 1
        v = lpips.normalize_tensor(model.net(x)[0])
        for i, j in combinations(range(5), 2):
            ref = model.lins[0]((v[i : i + 1] - v[j : j + 1]) ** 2).mean()
            self.assertAlmostEqual(score[i, j], ref.item(), places=6)
