"""Protocol tests without loading the generator, images or CRISP weights."""

from collections import Counter
import unittest

import numpy as np
import torch

from zju_full_bank import partition, validate_record
from zju_full_detector import make_schedule, gpu_focal, AlignedUpsample


class FullProtocolTests(unittest.TestCase):
    def test_partition(self):
        rows = [
            dict(key=f"pattern{p}_{i:03}", label=f"pattern{p}") for p in range(16, 20) for i in range(500)
        ]
        preview = [rows[i + 500 * p] for i in range(8) for p in range(4)]
        chunks = partition(rows, preview)
        self.assertEqual(
            {k: len(v) for k, v in chunks.items()}, dict(probe0=16, probe1=16, bank0=984, bank1=984)
        )
        self.assertEqual(
            Counter(r["key"] for part in chunks.values() for r in part), Counter(r["key"] for r in rows)
        )
        for v in chunks.values():
            for i in range(0, len(v), 4):
                self.assertEqual(
                    [x["label"] for x in v[i : i + 4]], ["pattern16", "pattern17", "pattern18", "pattern19"]
                )
        with self.assertRaises(ValueError):
            partition(rows, preview + [preview[0]])

    def test_missing_cfg_or_wrong_seed(self):
        row = dict(key="pattern16_004", seed=436004, mask_sha="m", guide_sha="g")
        good = dict(row, scale=3.0, calls=[40, 40])
        validate_record(row, good)
        for err in [dict(calls=[40]), dict(seed=436005), dict(scale=2), dict(guide_sha="wrong")]:
            with self.assertRaises(ValueError):
                validate_record(row, dict(good, **err))

    def test_all_samples_each_epoch(self):
        orders = make_schedule(2000, 20, 7)
        self.assertEqual(orders.shape, (20, 500, 4))
        self.assertTrue(np.array_equal(orders, make_schedule(2000, 20, 7)))
        self.assertFalse(np.array_equal(orders, make_schedule(2000, 20, 0)))
        for items in orders:
            np.testing.assert_array_equal(np.sort(items.flatten()), np.arange(2000))

    def test_binary_focal_loss_and_gradient(self):
        torch.manual_seed(2)
        scores = torch.randn(8, 2, 7, 11, requires_grad=True)
        labels = torch.randint(0, 2, (8, 7, 11)).bool()
        out = gpu_focal(scores, labels)
        probs = scores.softmax(1)
        hot = torch.nn.functional.one_hot(labels.long(), 2).float().clamp(1e-5, 1.0 - 1e-5)
        pt = (hot * probs.permute(0, 2, 3, 1)).sum(-1) + 1e-5
        ref = (-((1 - pt) ** 2) * pt.log()).mean()
        torch.testing.assert_close(out, ref)
        a, b = [torch.autograd.grad(loss, scores)[0] for loss in [out, ref]]
        torch.testing.assert_close(a, b)


class UpsampleTest(unittest.TestCase):
    def test_resize_agrees_with_pytorch(self):
        torch.manual_seed(101)
        for side in (8, 16, 32, 64, 128):
            x = torch.randn(2, 4, side, side, requires_grad=True)
            ref = torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)(x)
            module = AlignedUpsample(side)
            value = module(x)
            self.assertTrue(torch.equal(value, ref))
            self.assertEqual(len(module.state_dict()), 0)
            grad = torch.randn_like(value)
            a, b = [torch.autograd.grad(t, x, grad)[0] for t in [ref, value]]
            torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
