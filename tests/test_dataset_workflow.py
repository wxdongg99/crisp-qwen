"""Exercise dataset boundaries and the actual process runner without loading Qwen."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from crisp_qwen.data.adapters.anomalydiffusion import (
    binary,
    foreground,
    matched,
    prepare,
    select_masks,
    split_keys,
)
from crisp_qwen.evaluation.native.entry import classification, localization
from crisp_qwen.data.spec import panel_for, profile
from crisp_qwen.workflow.entry import flags, main, select_stages
from crisp_qwen.core.job import Job
from crisp_qwen.workflow.executors.local import Runner
from crisp_qwen.evaluation.zju.summary import discover_methods
from crisp_qwen.core.io import read
from crisp_qwen.data.zju.cohort_ids import CLASSES


class DatasetTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.category = "widget"
        self.label = "edge_chip"
        self.source = self.root / "original" / self.category
        self.masks = self.root / "bank" / self.category / self.label
        self.out = self.root / "units"
        self.gt = self.source / "ground_truth" / self.label
        self.test = self.source / "test" / self.label
        for p in [self.source / "train/good", self.source / "test/good", self.test, self.gt, self.masks]:
            p.mkdir(parents=True)
        self.image(self.source / "train/good/a.png", 112)
        self.image(self.source / "test/good/b.png", 132)
        for i in (100, 20, 2, 1, 10, 3, 40, 6, 5):
            self.image(self.test / f"{i}.png", i)
            self.mask(self.gt / f"{i}.png", 1)
        self.mask(self.masks / "2.png", 255)
        self.mask(self.masks / "10.png", 1)

    @staticmethod
    def image(path, value):
        Image.new("RGB", (60, 30), (value, 40, 80)).save(path)

    @staticmethod
    def mask(path, value):
        m = Image.new("L", (60, 30))
        m.paste(value, (20, 8, 26, 14))
        m.save(path)

    def prepare(self, spec=None):
        prepare(
            self.out,
            spec or profile("visa"),
            self.category,
            [self.label],
            self.source.parent,
            self.masks.parents[1],
            2,
        )

    def test_rectangular_visa_and_native_evaluation(self):
        self.prepare()
        pilot = self.out / self.label / "pilot/data"
        records = read(pilot / "manifest.json")
        self.assertEqual([r["image"] for r in records[:4]], ["1.png", "2.png", "3.png", "5.png"])
        self.assertEqual([r["split"] for r in records], ["train"] * 3 + ["val"] * 3 + ["holdout"] * 3)
        unit = read(pilot / "unit.json")
        self.assertEqual(panel_for(dict(unit=unit)).train, tuple(r["key"] for r in records[:3]))
        self.assertEqual(len(list((pilot / "pairs").iterdir())), 6)
        data = self.out / self.label / "data"
        first = read(data / "manifest.json")[0]
        self.assertEqual(first["category"], "widget")
        self.assertEqual(first["mask"], "2.png")
        self.assertIn("edge chip", first["caption"])
        self.assertNotIn("textile", first["caption"])
        with Image.open(data / "pairs" / first["key"] / "guide.png") as im:
            self.assertEqual(im.size, (256, 256))
            self.assertEqual(im.getpixel((97, 93)), (255, 0, 255))
            self.assertEqual(im.getpixel((0, 0)), (112, 40, 80))
        native = self.out / "mvtec-input/widget"
        self.assertTrue((native / "test/edge_chip/000000.png").samefile(self.test / "1.png"))
        with Image.open(native / "ground_truth/edge_chip/000000_mask.png") as im:
            self.assertEqual(im.getextrema(), (0, 255))
            self.assertEqual(im.size, (60, 30))
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_mvtec_suffix_and_pad(self):
        for p in self.gt.iterdir():
            p.rename(p.with_name(p.stem + "_mask.png"))
        self.prepare(dict(profile("mvtec"), resize="pad"))
        with Image.open(self.out / self.label / "pilot/data/pairs/edge_chip_0000/target.png") as im:
            self.assertEqual(im.getpixel((0, 0)), (0, 0, 0))
            self.assertNotEqual(im.getpixel((100, 100)), (0, 0, 0))

    def test_bad_stems_and_leakage_leave_no_output(self):
        (self.gt / "2.png").rename(self.gt / "99.png")
        with self.assertRaisesRegex(ValueError, "ground truth"):
            self.prepare()
        self.assertFalse(self.out.exists())
        (self.gt / "99.png").rename(self.gt / "2.png")
        self.image(self.test / "1.jpg", 99)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            matched(self.source, self.label, "")
        (self.test / "1.jpg").unlink()
        self.image(self.source / "train/good/a.png", 100)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.prepare()
        self.assertFalse(self.out.exists())

    def test_small_classes_do_not_borrow_evaluation_images(self):
        with self.assertRaisesRegex(ValueError, "empty split"):
            split_keys(profile("visa"), self.label, 2)
        split = split_keys(profile("visa"), self.label, 3)
        self.assertEqual([len(v) for v in split.values()], [1, 2, 0])

    def test_multilabel_foreground_in_real_and_generated_masks(self):
        ids = np.array([[0, 1, 2, 4], [4, 2, 1, 0]], dtype=np.uint8)
        for mode in ("L", "P"):
            mask = Image.fromarray(ids)
            if mode == "P":
                mask.putpalette(bytes(768))
            path = self.masks / (mode + ".png")
            mask.save(path)
            np.testing.assert_array_equal(np.asarray(binary(path)), (ids > 0) * 255)
            selected, _ = select_masks([path], "stretch", 1, "strict")
            self.assertEqual(selected, [path])
        intensities = np.array([0, 1, 2, 4, 127, 128, 250, 255], dtype=np.uint8)
        np.testing.assert_array_equal(foreground(intensities), intensities >= 128)
        self.assertFalse(foreground(np.zeros(3)).any())

    def test_mask_reuse_requires_explicit_choice(self):
        blank = self.masks / "blank.png"
        self.mask(blank, 0)
        paths = [blank, self.masks / "2.png"]
        with self.assertRaisesRegex(ValueError, "Empty"):
            select_masks(paths, "stretch", 1, "strict")
        with self.assertRaisesRegex(ValueError, "valid masks"):
            select_masks(paths, "stretch", 2, "valid")
        selected, stats = select_masks(paths, "stretch", 2, "cycle")
        self.assertEqual(stats["reused"], 1)
        self.assertEqual(stats["invalid"], ["blank.png"])
        self.assertEqual(selected, [paths[1], paths[1]])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_plan_without_side_effects(self):
        folder = self.root / "run with spaces"
        log = io.StringIO()
        with redirect_stdout(log), patch.object(
            sys, "argv", ["experiment", "--run", str(folder), "--gpus", "0,1", "--dry-run"]
        ):
            main()
        self.assertFalse(folder.exists())
        plan = log.getvalue()
        self.assertEqual(plan.count("train_zju_lfp.py"), len(CLASSES))
        self.assertEqual(plan.count("zju_cfg.py"), 2)
        self.assertIn("--projection area", plan)
        self.assertIn("--match-classifier", plan)
        self.assertIn("--methods qwen_lora", plan)
        self.assertNotIn("--checkpoint ", plan)
        self.assertEqual(select_stages("train,prepare"), ("data", "cache", "train"))
        with self.assertRaises(ValueError):
            select_stages("train,unknown")
        self.assertEqual(
            flags(foo_bar="two words", names=[1, 2], skip=False),
            ("--foo-bar", "two words", "--names", 1, 2),
        )

    def test_resume_and_tamper_checks(self):
        engine = Runner(self.root, ["3"], ["data"], False)
        engine.state.mkdir()
        file = self.root / "out"
        script = self.root / "write.py"
        script.write_text(
            "import sys,os\nwith open(sys.argv[1],'x') as f: f.write(os.environ['CUDA_VISIBLE_DEVICES'])\n"
        )
        job = Job("item", str(script), (file,), (file,))
        plan = self.root / "experiment.json"
        plan.write_text("{}")
        engine.group("data", [job])
        self.assertEqual(file.read_text(), "3")
        plan.write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, "Changed experiment plan"):
            engine.group("data", [job])
        plan.write_text("{}")
        engine.group("data", [job])
        file.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Changed outputs"):
            engine.group("data", [job])

    def test_failure_cannot_publish_or_continue(self):
        engine = Runner(self.root, ["0"], ["data"], False)
        engine.state.mkdir()
        script = self.root / "fail.py"
        script.write_text("raise SystemExit(17)")
        job = Job("failed", str(script), (), (self.root / "out",))
        with self.assertRaisesRegex(RuntimeError, "exited 17"):
            engine.group("data", [job])
        self.assertFalse(engine.record(job).exists())
        with self.assertRaisesRegex(ValueError, "resume"):
            engine.group("data", [job])
        with self.assertRaisesRegex(ValueError, "prerequisite"):
            engine.group("cache", [job])

    def test_discovery_includes_incomplete_methods_for_validation(self):
        for name in ["z", "a", ".work"]:
            (self.root / "eval" / name).mkdir(parents=True)
        self.assertEqual(discover_methods(self.root), ["a", "z"])

    def test_native_batches_are_weighted_by_their_actual_size(self):
        self.assertEqual(classification("Epoch: 0 Accuracy: 0.5000\nAccuracy: 1.0000\n", 103), [53 / 103])
        with self.assertRaisesRegex(ValueError, "batches"):
            classification("Epoch: 0 Accuracy: 1.0000", 103)
        row = localization(
            "Epoch: 0\nAUC Image: 0.1\nAP Image: 0.2\nAUC Pixel: 0.3\nAP Pixel: 0.4\nPRO Pixel:0.5"
        )[0]
        self.assertEqual(row["ap_p"], 0.4)
