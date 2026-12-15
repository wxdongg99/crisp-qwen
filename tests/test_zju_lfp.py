import unittest

import numpy as np
import torch

from zju_lfp import augment, reduce_mask, region_losses, make_order


class LfpTests(unittest.TestCase):
    def test_preserves_identity_and_transforms_mask_together(self):
        mask = np.zeros((256, 256), bool)
        mask[4:32, 37:51] = True
        rgb = np.repeat((mask * 200).astype("uint8")[:, :, None], 3, 2)
        for i in range(24):
            im, m, _ = augment(rgb, mask, i, 23)
            self.assertTrue(m.any())
            self.assertTrue(np.array_equal(m, augment(rgb, mask, i, 23)[1]))
            self.assertGreater((((im[:, :, 0] > 100) & m).sum() / m.sum()), 0.90)
            if not i:
                np.testing.assert_array_equal(im, rgb)
                np.testing.assert_array_equal(m, mask)
        mask[:] = False
        mask[0, 255] = True
        for i in range(24):
            self.assertTrue(augment(rgb, mask, i, 2)[1].any())

    def test_reduction_preserves_area(self):
        m = torch.zeros(2, 1, 32, 32)
        m[0, 0, 0, 1] = 1
        m[1, 0, 4:6, 4:6] = 1
        out = reduce_mask(m)
        self.assertEqual(tuple(out.shape), (2, 256))
        self.assertEqual(float(out[0, 0]), 0.25)
        self.assertEqual(float(out[1, 34]), 1.0)
        torch.testing.assert_close(out.mean(1), m.flatten(1).mean(1))

    def test_loss_is_per_image_and_empty_support_falls_back(self):
        error = torch.tensor(
            [[[8.0], [2.0], [2.0], [2.0]], [[6.0], [6.0], [2.0], [2.0]]], requires_grad=True
        )
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        glob, fg, bg = region_losses(error, mask)
        torch.testing.assert_close(glob, torch.tensor([3.5, 4.0]))
        torch.testing.assert_close(fg, torch.tensor([8.0, 6.0]))
        torch.testing.assert_close(bg, torch.tensor([2.0, 2.0]))
        ((fg + bg) * 0.5).mean().backward()
        self.assertEqual(float(error.grad[0, 0, 0]), 0.25)
        for x in (0.0, 1.0):
            a, b, c = region_losses(error, mask * 0 + x)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)

    def test_order_and_resume(self):
        steps = make_order(24, 24, 8000, 23)
        self.assertEqual(len(steps), 8000)
        self.assertEqual(steps[:1000], make_order(24, 24, 1000, 23))
        self.assertEqual(set(steps[:576]), set(range(576)))
        for i in range(0, 7992, 24):
            self.assertEqual(len({v // 24 for v in steps[i : i + 24]}), 24)


if __name__ == "__main__":
    unittest.main()
