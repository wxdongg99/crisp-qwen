"""CPU checks for unpaired mask targets, text-only training and binary delivery."""

import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from research.t2i.t2i_mask_data import build, translated
from research.t2i.t2i_mask_render import binarize, valid
from research.t2i.train_t2i_mask import SOURCE_SHA, TRAINER, WEIGHTS, command, export_snapshots, verify
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read


class T2IMasks(unittest.TestCase):
    def test_rgb_threshold_is_strict_and_backward_compatible(self):
        a = np.array(
            [[[127, 127, 128], [128, 128, 127], [230, 229, 229], [230, 230, 229]]], dtype="uint8"
        )
        im = Image.fromarray(a)
        self.assertEqual(binarize(im).tolist(), [[False, False, False, True]])
        self.assertEqual(binarize(im, 0.5).tolist(), [[False, True, True, True]])
        for v in (True, -1, 0, 1, float("nan"), float("inf"), "0.5"):
            with self.assertRaises(ValueError):
                binarize(im, v)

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

    def test_routed_snapshots_are_complete_and_do_not_duplicate_weights(self):
        argv = command("model", "data", "out", 256, 2000, 23, 500)
        self.assertEqual(argv[argv.index("--checkpointing_steps") + 1], "500")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {key: root / key for key in ["grid/cut", "leather/cut"]}
            for key, folder in runs.items():
                path = folder / "checkpoint-500" / WEIGHTS
                path.parent.mkdir(parents=True)
                path.write_text(key)
            with self.assertRaisesRegex(ValueError, "Missing snapshot"):
                export_snapshots(root, "panel", runs, [500, 1000])
            self.assertFalse((root / "snapshots").exists())
            export_snapshots(root, "panel", runs, [500])
            route = root / "snapshots/500"
            expected = {}
            for key, folder in runs.items():
                path = folder / "checkpoint-500" / WEIGHTS
                expected[key] = digest(path)
                self.assertTrue(path.samefile(route / key / WEIGHTS))
            self.assertEqual(read(route / "routes.json"), {"manifest": "panel", "weights": expected})

    def test_panel_includes_rejections_and_unpaired_history(self):
        from research.t2i.t2i_compare import check_slots, paired_changes, summarize

        rows = [
            dict(
                group="a/b",
                index=i,
                pixels=str(i),
                usable=i > 0,
                exact=False,
                seed=3 + i,
                area_pct=2 * i,
                match=float(i),
                closest_iou=0.2 * i,
            )
            for i in range(2)
        ]
        check_slots(rows, ["a/b"], 2, 3)
        (change,) = paired_changes({"a": rows, "b": list(reversed(rows))}, 2)
        self.assertEqual((change["shape_change_pp"], change["p025_pp"], change["p975_pp"]), (0, 0, 0))
        check_slots([dict(r, seed="") for r in rows], ["a/b"], 2)
        with self.assertRaisesRegex(ValueError, "Seed order"):
            check_slots(rows, ["a/b"], 2, 4)
        with self.assertRaisesRegex(ValueError, "slots"):
            check_slots([rows[0], rows[0]], ["a/b"], 2)
        if importlib.util.find_spec("scipy"):
            s = summarize("study", "all", rows, [rows[1]])
            self.assertEqual(s["matched_below80"], 1.0)
            self.assertEqual((s["valid"], s["blank"], s["keep"]), (1, 1, 1))
            self.assertEqual(
                (s["area_p50_pct"], s["median_mae_pp"], s["area_w1_pp"], s["match_pct"]), (1, 1, 1, 50)
            )

    def test_foreground_and_background_recover_unweighted_mse(self):
        from research.t2i.t2i_velocity import fractions

        e = np.array([[1.0, 3.0], [0.5, 4.0]])
        w = np.array([[0.0, 0.125], [1.0, 0.0]])
        for a in (w, w > 0):
            area, fg, bg = fractions(e, a)
            np.testing.assert_allclose(area * fg + (1 - area) * bg, e.mean(axis=1))
            np.testing.assert_allclose(fg, [3.0, 0.5])
        with self.assertRaisesRegex(ValueError, "Empty"):
            fractions(e, np.zeros_like(w))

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

    def test_history_keeps_rejected_masks_and_separate_original_slots(self):
        if not all(importlib.util.find_spec(n) for n in ("cv2", "scipy")):
            self.skipTest("Use the CRISP interpreter for geometric diagnostics")
        from research.t2i.t2i_history import historical
        from crisp_qwen.core.hashing import hash_bytes
        import csv

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            masks = root / "masks/part/cut"
            records = root / "pairs/part/cut/data"
            dst = records / "pairs/cut_0000"
            for d in [masks, dst, root / "part/test/cut", root / "part/ground_truth/cut"]:
                d.mkdir(parents=True)
            for i in range(3):
                im = Image.new("L", (256, 256))
                im.paste(255, (i + 1, 8, i + 4, 13))
                im.save(root / f"part/ground_truth/cut/{i}_mask.png")
                im.save(root / f"part/test/cut/{i}.png")
            Image.new("L", (256, 256)).save(masks / "2.png")
            im.save(masks / "10.png")
            im.save(dst / "mask.png")
            record = dict(
                number=0,
                category="part",
                label="cut",
                key="cut_0000",
                mask="10.png",
                mask_file_sha=digest(masks / "10.png"),
                mask_sha=hash_bytes(np.asarray(im) > 0),
            )
            (records / "manifest.json").write_text(json.dumps([record]))
            build(root, "mvtec", ["part"], root / "panel", 4)
            historical(root / "panel", root / "masks", root / "pairs", 1, root / "audit")
            for label, expected, validity in [
                ("crisp_raw", "2.png", "False"),
                ("crisp_archive", "10.png", "True"),
            ]:
                with (root / "audit" / label / "per_mask.csv").open() as f:
                    (row,) = csv.DictReader(f)
                self.assertEqual((row["source"], row["usable"]), (expected, validity))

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
            "mask_metrics", Path(__file__).resolve().parents[1] / "research/t2i/t2i_masks.py"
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
