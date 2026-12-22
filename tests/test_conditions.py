"""Strict generation slot replay must reject substitution, reordering and wrong source labels."""

import tempfile
import unittest
from pathlib import Path
from PIL import Image
from crisp_qwen.data.adapters.anomalydiffusion import prepare
from crisp_qwen.data.spec import profile
from crisp_qwen.core.io import read, atomic_json
from crisp_qwen.core.hashing import digest


class ArchiveReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "archive/widget/widget/abrasion_run"
        self.data = self.root / "source/widget"
        self.masks = self.root / "bank/widget/abrasion"
        for d in ("train/good", "test/good", "test/abrasion", "ground_truth/abrasion"):
            (self.data / d).mkdir(parents=True)
        for d in ("image", "ori", "mask", "sample_meta"):
            (self.archive / d).mkdir(parents=True)
        self.masks.mkdir(parents=True)
        for i in range(6):
            Image.new("RGB", (256, 256), (15 + i, 20, 32)).save(self.data / f"test/abrasion/{i}.png")
            m = Image.new("L", (256, 256))
            m.paste(255, (6, 6, 10, 10))
            m.save(self.data / f"ground_truth/abrasion/{i}.png")
        Image.new("RGB", (256, 256), "blue").save(self.data / "test/good/1.png")
        for i, color in enumerate(["green", "red"]):
            base = Image.new("RGB", (256, 256), color)
            base.save(self.data / f"train/good/{i}.png")
            base.save(self.archive / f"ori/{1 - i}.jpg")
            Image.new("RGB", (256, 256), (33, 88, i + 15)).save(self.archive / f"image/{1 - i}.jpg")
            m = Image.new("L", (256, 256))
            m.paste(255, (10, 2, 10 + 4 * (i + 1), 9))
            m.save(self.masks / f"{i}.png")
            m.save(self.archive / f"mask/{1 - i}.jpg")
            atomic_json(
                self.archive / f"sample_meta/{1 - i}.json",
                dict(
                    sample="widget",
                    anomaly="abrasion",
                    normal_path=f"widget/train/good/{i}.png",
                    source_mask_path=f"{i}.png",
                ),
            )

    def prepare(self, **kwargs):
        prepare(
            self.root / "units",
            profile("visa"),
            "widget",
            ["abrasion"],
            self.data.parent,
            self.masks.parents[1],
            2,
            conditions_from=self.root / "archive",
            **kwargs,
        )

    def test_source_follows_recorded_slots_and_preserves_archive_bytes(self):
        self.prepare()
        rows = read(self.root / "units/abrasion/data/manifest.json")
        self.assertEqual(
            [(r["base"], r["mask"], r["area"]) for r in rows],
            [("1.png", "1.png", 56), ("0.png", "0.png", 28)],
        )
        with Image.open(self.root / "units/abrasion/data/pairs/abrasion_0000/base.png") as im:
            self.assertEqual(im.getpixel((0, 0)), (255, 0, 0))
        for kind in ("image", "mask", "ori"):
            ref = self.root / f"units/reference/widget/abrasion/{kind}/0000.jpg"
            self.assertEqual(digest(ref), digest(self.archive / f"{kind}/0.jpg"))

    def test_changed_archived_normal_cannot_be_paired(self):
        Image.new("RGB", (256, 256), "yellow").save(self.archive / "ori/1.jpg")
        with self.assertRaisesRegex(ValueError, "normal"):
            self.prepare()
        self.assertFalse((self.root / "units").exists())

    def test_other_mask_and_untrusted_names_are_rejected(self):
        path = self.archive / "sample_meta/0.json"
        item = read(path)
        for value in ["0.png", "../abrasion/1.png"]:
            atomic_json(path, dict(item, source_mask_path=value))
            with self.assertRaises(ValueError):
                self.prepare()
            self.assertFalse((self.root / "units").exists())

    def test_filter_never_skips_or_reorders_paired_slots(self):
        with self.assertRaisesRegex(ValueError, "area"):
            self.prepare(min_mask_area=30)
        self.assertFalse((self.root / "units").exists())

    def test_evaluation_rejects_a_substituted_original_after_export(self):
        import shutil
        from types import SimpleNamespace
        from crisp_qwen.evaluation.native.workflow import conditions

        self.prepare()
        out = self.root / "sets/method/widget/abrasion"
        for name in ("ori", "mask"):
            (out / name).mkdir(parents=True)
        src = self.root / "units/abrasion/data/pairs"
        for i in (0, 1):
            folder = src / f"abrasion_{i:04d}"
            for k, from_name in [("ori", "base"), ("mask", "mask")]:
                shutil.copyfile(folder / (from_name + ".png"), out / k / f"{i:04d}.png")
        p = SimpleNamespace(
            category="widget",
            method="method",
            labels=["abrasion"],
            samples=2,
            conditions_from=self.root / "archive",
        )
        conditions(self.root, p)
        shutil.copyfile(out / "ori/0001.png", out / "ori/0000.png")
        with self.assertRaises(ValueError):
            conditions(self.root, p)


class MaskPolicy(unittest.TestCase):
    def test_automatic_floor_and_replay_codec(self):
        from crisp_qwen.data.masks.policy import threshold
        from crisp_qwen.data.masks.archive import same_jpeg, codec

        self.assertEqual(threshold(1, []), 1)
        self.assertEqual(threshold("auto", [2, 5, 5000]), 1)
        self.assertEqual(threshold("auto", [10, 11]), 2)
        with self.assertRaises(ValueError):
            threshold("auto", [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "0.jpg"
            base = Image.new("RGB", (256, 256), (48, 48, 48))
            base.save(path, "JPEG", comment=b"other writer")
            with Image.open(path) as ori:
                self.assertFalse(same_jpeg(ori, base, "wrong", path, {}))
                self.assertFalse(same_jpeg(ori, base, "wrong", path, codec()))
                other = dict(codec(), pillow="other")
                self.assertTrue(same_jpeg(ori, base, "wrong", path, other))
                self.assertFalse(same_jpeg(ori, Image.new("RGB", base.size, "red"), "wrong", path, other))
