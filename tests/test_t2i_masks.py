"""CPU checks for unpaired mask targets, text-only training and binary delivery."""

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from t2i_mask_data import build, translated
from t2i_mask_render import binarize, valid
from train_t2i_mask import SOURCE_SHA, TRAINER, command, verify
from zju_common import digest, read


class T2IMasks(unittest.TestCase):
    def test_official_trainer_and_flags(self):
        self.assertEqual(digest(TRAINER), SOURCE_SHA)
        argv = command("model", "dataset", "out", 256, 500, 23)
        self.assertEqual(Path(argv[2]).name, "train_dreambooth_lora_qwenimage21.py")
        for key, value in [
            ("--caption_column", "text"),
            ("--image_column", "image"),
            ("--rank", "4"),
            ("--lora_alpha", "4"),
            ("--max_train_steps", "500"),
        ]:
            self.assertEqual(argv[argv.index(key) + 1], value)
        self.assertNotIn("--push_to_hub", argv)
        self.assertNotIn("--condition_image_column", argv)

    def test_imagefolder_targets_only_and_reject_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("test", "ground_truth"):
                (root / "part" / folder / "narrow_cut").mkdir(parents=True)
            for i in range(9):
                target = Image.new("L", (64, 64))
                target.paste(255, (i + 2, 10, i + 6, 16))
                target.save(root / f"part/ground_truth/narrow_cut/{i}_mask.png")
                Image.new("RGB", (64, 64), (200, i, 50)).save(root / f"part/test/narrow_cut/{i}.png")
            out = root / "targets"
            build(root, "mvtec", ["part"], out, 12)
            meta, groups = verify(out, "repeat")
            self.assertEqual(meta["groups"]["part/narrow_cut"]["support"], [0, 1, 2])
            self.assertEqual(len(groups["part/narrow_cut"]), 12)
            for mode, n in [("repeat", 3), ("augment", 12)]:
                data = read(out / (mode + ".json"))["rows"]
                self.assertEqual(len({r["pixels"] for r in data}), n)
                self.assertEqual({r["source"] for r in data}, {0, 1, 2})
                manifest = (out / mode / "metadata.jsonl").read_text()
                for row in map(json.loads, manifest.splitlines()):
                    self.assertEqual(set(row), {"file_name", "text"})
                    with Image.open(out / mode / row["file_name"]) as im:
                        self.assertEqual(set(np.asarray(im).ravel()), {0, 255})
            (out / "repeat" / "00000.png").write_bytes(b"wrong target")
            with self.assertRaisesRegex(ValueError, "modified target"):
                verify(out, "repeat")

    def test_translation_preserves_thin_and_disconnected_foreground(self):
        m = np.zeros((32, 32), dtype=bool)
        m[:22, 0] = True
        m[30, 31] = True
        draws = [translated(m, random.Random(i)) for i in range(12)]
        self.assertTrue(all(v.sum() == 23 for v in draws))
        self.assertGreater(len({x.tobytes() for x in draws}), 1)

    def test_projected_intensities_and_boundary_rule(self):
        white = Image.new("RGBA", (30, 30), (0, 0, 0, 255))
        white.putpixel((0, 1), (229, 229, 229, 255))
        white.putpixel((3, 3), (230, 230, 230, 255))
        mask = binarize(white)
        self.assertEqual(int(mask.sum()), 1)
        self.assertTrue(valid(mask))
        self.assertFalse(valid(np.zeros_like(mask)))
        mask[0, :10] = True
        self.assertTrue(valid(mask))
        mask[0, 10] = True
        self.assertFalse(valid(mask))

    def test_iou_does_not_resize_the_shape(self):
        if not all(importlib.util.find_spec(name) for name in ("scipy", "cv2")):
            self.skipTest("Use the CRISP interpreter for geometric diagnostics")
        spec = importlib.util.spec_from_file_location(
            "mask_metrics", Path(__file__).resolve().parents[1] / "analysis/t2i_masks.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        a = np.zeros((15, 15), dtype=bool)
        a[2:6, 3] = True
        a[5, 4:7] = True
        b = np.roll(np.rot90(a), 2, axis=0)
        ref = (int(a.sum()), mod.symmetries(a))
        self.assertEqual(mod.best_iou((int(b.sum()), mod.crop(b)), ref), 1)
        b[2, 2] = True
        self.assertAlmostEqual(mod.best_iou((int(b.sum()), mod.crop(b)), ref), 7 / 8)
