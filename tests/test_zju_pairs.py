"""CPU tests. Run with PYTHONPATH=scripts."""

import unittest

import numpy as np
from PIL import Image

from crisp_qwen.cli.edit import prepare_condition
from crisp_qwen.core.images import GUIDE, interpolate, mark


class GuideTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.arange(36, dtype="uint8").reshape(3, 4, 3)
        self.mask = np.zeros((3, 4), dtype=bool)
        self.mask[1, 1:3] = True
        self.image = Image.fromarray(self.rgb)

    def test_hidden_pixels_do_not_affect_guide_or_interpolation(self):
        changed = self.rgb.copy()
        changed[self.mask] = 255
        for operation in (mark, interpolate):
            a = np.asarray(operation(self.image, self.mask))
            b = np.asarray(operation(Image.fromarray(changed), self.mask))
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[~self.mask], self.rgb[~self.mask])
        self.assertTrue((np.asarray(mark(self.image, self.mask))[self.mask] == GUIDE).all())

    def test_invalid_region(self):
        for m in (
            np.ones((3, 4), bool),
            np.zeros((3, 4), bool),
            np.eye(2, dtype=bool),
            self.mask.astype("uint8"),
        ):
            with self.assertRaises(ValueError):
                mark(self.image, m)
        with self.assertRaises(ValueError):
            prepare_condition(self.image, Image.new("L", (1, 2)))

    def test_binary_and_compressed_mask(self):
        target = mark(self.image, self.mask)
        for bg, fg in [(0, 1), (0, 255), (7, 235)]:
            m = Image.fromarray(np.where(self.mask, fg, bg).astype("uint8"))
            self.assertEqual(prepare_condition(self.image, m).convert("RGB").tobytes(), target.tobytes())
        self.assertEqual(prepare_condition(self.image).convert("RGB").tobytes(), self.image.tobytes())

    def test_interpolation_for_mask_spanning_both_axes(self):
        m = self.mask.copy()
        m[1, :] = True
        m[:, 1] = True
        filled = np.asarray(interpolate(self.image, m))
        np.testing.assert_array_equal(filled[1, 1], np.rint(self.rgb[~m].mean(0)))


if __name__ == "__main__":
    unittest.main()
