import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from crisp_qwen.core.io import indexed_images
import numpy as np
from PIL import Image

from crisp_qwen.data.zju.bank import decode_mask, sample_preview
from crisp_qwen.cli.edit import guidance_kwargs


class MaskbankTests(unittest.TestCase):
    def test_order_across_image_formats_and_reject_duplicates(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("10.png", "2.JPG", "001.png", "notes.txt"):
                (root / name).touch()
            self.assertEqual(list(indexed_images(root)), [1, 2, 10])
            (root / "1.jpg").touch()
            with self.assertRaises(ValueError):
                indexed_images(root)

    def test_mask_threshold(self):
        x = np.full((256, 256), 3, np.uint8)
        x[3, :] = 127
        x[4, :] = 128
        region = decode_mask(Image.fromarray(x))
        self.assertEqual(region.sum(), 256)
        self.assertTrue(region[4].all())
        with self.assertRaises(ValueError):
            decode_mask(Image.new("L", (256, 256)))

    def test_balanced_preview(self):
        rows = [dict(number=i, area=(i * 17) % 500, mask_sha=str(i // 2)) for i in range(500)]
        a = sample_preview(rows, 8)
        self.assertEqual(a, sample_preview(list(reversed(rows)), 8))
        self.assertEqual(len(set(r["mask_sha"] for r in a)), 8)
        self.assertEqual([r["number"] % 4 for r in a], list(range(4)) * 2)

    def test_cfg_activation(self):
        self.assertEqual(guidance_kwargs(1, None), {"true_cfg_scale": 1})
        self.assertEqual(guidance_kwargs(2, None), {"true_cfg_scale": 2, "negative_prompt": ""})
        self.assertEqual(guidance_kwargs(1.5, "text")["negative_prompt"], "text")
        for bad in [0, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                guidance_kwargs(bad, "")
