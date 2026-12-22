"""CRISP paired geometry and deterministic per-visit feature addressing."""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from crisp_qwen.generation.qwen.augment import (
    CRISP,
    augmentation_options,
    crisp_view,
    fresh_views,
    protect_support,
)
from crisp_qwen.generation.qwen.views import reduce_mask, validate_manifest, view_slots
from crisp_qwen.generation.qwen.batches import training_schedule
from crisp_qwen.data.zju.cohort_ids import CLASSES, TRAIN, VALIDATION
from crisp_qwen.data.spec import REAL_IDS
from crisp_qwen.core.geometry import SIZE


class CrispAugmentation(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((SIZE, SIZE), dtype=bool)
        self.mask[56:119, 130:172] = True
        self.img = np.repeat(self.mask[:, :, None], 3, axis=2).astype("uint8") * 255

    def test_alignment_repeatability_and_isolated_rng(self):
        before = random.getstate()
        self.assertTrue(np.array_equal(crisp_view(self.img, self.mask, 0, 23)[0], self.img))
        for i in range(1, 12):
            image, mask, state = crisp_view(self.img, self.mask, i, 23)
            self.assertTrue(0 <= state["angle"] <= 20)
            np.testing.assert_array_equal(image, crisp_view(self.img, self.mask, i, 23)[0])
            self.assertTrue(mask.any())
            self.assertTrue((image[:, :, 0][mask] >= 127).all())
            self.assertFalse((image[:, :, 0][~mask] > 128).any())
        self.assertEqual(random.getstate(), before)

    def test_corner_mask_and_duplicate_draw(self):
        self.mask[:] = False
        self.mask[0, 0] = True
        self.assertTrue(crisp_view(self.img, self.mask, 1, 23)[1].any())
        sources = [(self.img, self.mask, dict(key="a"))]
        with patch(
            "crisp_qwen.generation.qwen.augment.crisp_view",
            return_value=(self.img, self.mask, dict(view=0)),
        ):
            with self.assertRaisesRegex(ValueError, "distinct"):
                list(fresh_views(sources, [(0, 0), (0, 1)], 23))

    def test_each_enabled_step_has_a_unique_view(self):
        cycle, budget, seed = 24, 2000, 23
        keys = [k for k, v in REAL_IDS.items() if v == "train"]
        slots = view_slots(cycle, seed, budget)
        rows = [dict(key=keys[j], view=step, split="train") for j, step in slots]
        rows.extend(dict(key=k, view=0, split="val") for k, v in REAL_IDS.items() if v == "val")
        meta = dict(views=cycle, rows=rows, augmentation=CRISP, seed=seed, steps_per_pattern=budget)
        self.assertEqual(validate_manifest(meta), len(rows) - VALIDATION)
        legacy = [dict(key=k, split="train") for k in keys for _ in range(cycle)]
        seen = set()
        for label in CLASSES:
            order, times, stream = training_schedule(rows, cycle, budget, seed, label, augmentation=CRISP)
            baseline, t0, s0 = training_schedule(legacy, cycle, budget, seed, label)
            self.assertEqual((times, stream), (t0, s0))
            self.assertEqual([rows[i]["key"] for i in order], [legacy[i]["key"] for i in baseline])
            self.assertTrue(0.4 < sum(i >= TRAIN for i in order) / budget < 0.6)
            for i, j in zip(order, stream):
                if i >= TRAIN:
                    self.assertNotIn(i, seen)
                    self.assertEqual(rows[i]["view"], j + 1)
                    seen.add(i)
            for short, full in zip(
                training_schedule(rows, cycle, 127, seed, label, augmentation=CRISP),
                (order, times, stream),
            ):
                self.assertEqual(short, full[:127])
        rows[TRAIN]["view"] += 1
        with self.assertRaises(ValueError):
            validate_manifest(meta)

    def test_configurable_probability_replays_old_and_new_manifests(self):
        keys = [k for k, v in REAL_IDS.items() if v == "train"]
        validation = [dict(key=k, view=0, split="val") for k, v in REAL_IDS.items() if v == "val"]
        plans = {}
        for probability in (0, 0.5, 0.9, 1):
            slots = view_slots(24, 23, 18, probability)
            rows = [dict(key=keys[j], view=i, split="train") for j, i in slots] + validation
            meta = dict(
                views=24,
                rows=rows,
                seed=23,
                augmentation=CRISP,
                steps_per_pattern=18,
                augment_probability=probability,
            )
            self.assertEqual(validate_manifest(meta), len(slots))
            order, _, _ = training_schedule(rows, 24, 72, 23, **augmentation_options(meta))
            plans[probability] = {j for j, i in enumerate(order) if rows[i]["view"]}
            if probability == 0.5:
                meta.pop("augment_probability")
                self.assertEqual(validate_manifest(meta), len(slots))
                self.assertEqual(
                    training_schedule(rows, 24, 72, 23, **augmentation_options(meta))[0], order
                )
            meta["augment_probability"] = 1 - probability if probability != 0.5 else 0
            with self.assertRaises(ValueError):
                validate_manifest(meta)
        self.assertEqual(plans[0], set())
        self.assertEqual(plans[1], set(range(72)))
        self.assertTrue(plans[0] < plans[0.5] < plans[0.9] < plans[1])
        self.assertEqual(augmentation_options({"views": 24}), {})
        for invalid in (-1, 1.1, float("nan"), True, None):
            with self.assertRaisesRegex(ValueError, "probability"):
                view_slots(24, 23, 18, invalid)
        with self.assertRaisesRegex(ValueError, "Legacy"):
            validate_manifest(dict(views=24, seed=23, augment_probability=1))

    def test_reuse_weights_real_visits_instead_of_cache_slots(self):
        from analysis.augmentation import measure

        rows = [dict(key="a", view=i, split="train") for i in range(4)]
        rows.append(dict(key="b", view=0, split="train"))
        # Two cache entries contain the same pixels. The fourth entry is never visited.
        history = [dict(key=rows[i]["key"], view=i) for i in [0, 0, 0, 1, 2, 4]]
        samples = measure(rows, ["orig", "dup", "dup", "unused", "other"], history)
        self.assertEqual(samples["visits"], 6)
        self.assertEqual(samples["distinct_rgb"], 3)
        self.assertEqual(samples["all_pairs"], dict(pairs=10, identical=4, fraction=0.4))
        self.assertEqual(samples["augmented_pairs"]["fraction"], 1)
        self.assertIsNone(measure(rows, ["a"], history[:1])["all_pairs"]["fraction"])
        rows[-1]["split"] = "val"
        with self.assertRaises(ValueError):
            measure(rows, ["orig", "dup", "dup", "unused", "other"], history)

    def test_projection_fallback_only_on_augmented_misses(self):
        raw = torch.zeros(2, 1, 256, 256)
        raw[:, :, 0, 0] = 1
        hard = torch.zeros(2, 1, 32, 32)
        hard[0, 0, :2, :2] = 1
        rows = [dict(split="val", view=0), dict(split="train", view=1)]
        self.assertEqual(protect_support(raw, hard, reduce_mask(hard), rows), 1)
        self.assertEqual(hard[0].sum().item(), 4)
        self.assertEqual(hard[1, 0, 0, 0].item(), 1)
        self.assertEqual(rows[1]["projection_fallback"], "max_pool")
        hard.zero_()
        with self.assertRaisesRegex(ValueError, "validation"):
            protect_support(raw, hard, reduce_mask(hard), rows)

    def test_reference_may_only_replace_matched_clean_posteriors(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock

        from tests import require_qwen

        require_qwen()
        from crisp_qwen.generation.qwen.features import align_clean
        from safetensors.torch import save_file
        from crisp_qwen.core.hashing import digest

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = root / "inputs"
            src.mkdir()
            rows = [
                dict(key=k, split=s, caption=k, view=0)
                for section in ("train", "val")
                for k, s in REAL_IDS.items()
                if s == section
            ]
            pixels = np.arange(len(rows), dtype=np.uint8)
            masks = pixels > 0
            np.savez(src / "views.npz", target=pixels, mask=masks)
            meta = dict(
                views=1, seed=23, rows=rows, source_sha256="abc", arrays_sha256=digest(src / "views.npz")
            )
            manifest = src / "views.json"
            manifest.write_text(json.dumps(meta))
            path = root / "features.safetensors"
            save_file(
                {"target": torch.arange(len(rows)), "condition": torch.arange(len(rows)) + 10},
                path,
                metadata={"model": "base", "views_sha": digest(manifest)},
            )
            (root / "audit-runs.json").write_text(json.dumps({"cache_sha256": digest(path)}))
            # Move validation to new offsets and insert a distinct augmentation with the same key.
            config = dict(meta, rows=rows[:TRAIN] + [dict(rows[0], view=1)] + rows[TRAIN:])
            x = np.insert(pixels, TRAIN, 200)
            m = np.insert(masks, TRAIN, True)
            bank = {k: torch.full((len(x),), -1) for k in ("target", "condition")}
            vae = Mock()

            def align():
                return align_clean(root, config, x, m, bank, "base", vae)

            self.assertEqual(align(), digest(path))
            self.assertEqual(bank["target"].tolist(), [*range(TRAIN), -1, *range(TRAIN, len(rows))])
            self.assertEqual(
                bank["condition"].tolist(), [v + 10 if v != -1 else v for v in bank["target"].tolist()]
            )
            vae.check_cache.assert_called_once()
            m[0] = not m[0]
            with self.assertRaisesRegex(ValueError, "pixel mismatch"):
                align()
            (root / "audit-runs.json").write_text(json.dumps({"cache_sha256": "stale"}))
            with self.assertRaisesRegex(ValueError, "Unaudited"):
                align()

    def test_full_rotation_fits_label_and_never_reflects_the_defect(self):
        from crisp_qwen.generation.qwen.augment import DefectTransform

        foreground = np.zeros((SIZE, SIZE), dtype=bool)
        foreground[0, 0] = True
        foreground[-1, -1] = True
        foreground[85:89, :] = True
        image = np.repeat(np.where(foreground, 200, 50).astype(np.uint8)[..., None], 3, axis=2)
        transform = DefectTransform(image, foreground)
        steps = {}
        for i in range(1, 10001):
            angle = random.Random(f"crisp-v2/23/{i}/0").randrange(360)
            steps.setdefault(angle, i)
            if len(steps) == 360:
                break
        self.assertEqual(len(steps), 360)
        for angle, step in steps.items():
            rgb, mask, params = transform.draw(step, 23, 0)
            self.assertEqual(angle, params["angle"])
            self.assertIn(abs(params["offset"]), range(1, 7))
            self.assertTrue(0 < params["zoom"] <= 1.2)
            self.assertTrue((rgb[:, :, 0].astype(int) - params["offset"]).min() >= 49)
            # Constant background makes any spurious reflection or gray fill detectable.
            self.assertTrue((rgb[:, :, 0][~mask] <= 125 + params["offset"]).all())
            self.assertTrue((rgb[:, :, 0][mask] > 50 + params["offset"]).all())
            self.assertTrue(mask.any())
            self.assertFalse(mask[[0, -1], :].any() or mask[:, [0, -1]].any())

    def test_v2_replay_keeps_tiny_corner_support(self):
        from crisp_qwen.generation.qwen.augment import DefectTransform, CRISP_V2

        tiny = np.zeros((SIZE, SIZE), dtype=bool)
        tiny[231:234, 0] = 1
        image = np.full((SIZE, SIZE, 3), 60, np.uint8)
        image[tiny] = 140
        transform = DefectTransform(image, tiny)
        for i in range(1, 24):
            x, m, r = transform.draw(i, 23, 0)
            self.assertTrue(m.any())
            self.assertTrue((x[m, 0] > 60 + r["offset"]).all())
            self.assertEqual(r, transform.draw(i, 23, 0)[2])
        slots = [(0, 0), (0, 1), (0, 2)]
        batch = list(fresh_views([(image, tiny, dict(key="tiny"))], slots, 23, CRISP_V2))
        np.testing.assert_array_equal(batch[0][0], image)
        self.assertEqual(len({x.tobytes() for x, _, _ in batch}), 3)

    def test_paired_probability_uses_identical_slots_for_shared_steps(self):
        from crisp_qwen.generation.qwen.augment import CRISP_V2

        keys = [k for k, v in REAL_IDS.items() if v == "train"]
        slots = view_slots(24, 23, 36, 1)
        rows = [dict(key=keys[i], view=j, split="train") for i, j in slots]
        rows.extend(dict(key=k, view=0, split="val") for k, v in REAL_IDS.items() if v == "val")
        cfg = dict(augmentation=CRISP_V2, augment_probability=1.0)
        args = (rows, 24, 36, 23, CLASSES[0])
        full = training_schedule(*args, **cfg)
        part = training_schedule(*args, **augmentation_options(cfg, 0.8))
        self.assertEqual(full[1:], part[1:])
        self.assertTrue(any(i < TRAIN for i in part[0]))
        for i, j in zip(full[0], part[0]):
            self.assertEqual(rows[i]["key"], rows[j]["key"])
            self.assertTrue(i == j or j < TRAIN)
        with self.assertRaises(ValueError):
            augmentation_options(dict(cfg, augment_probability=0.8), 0.9)
        with self.assertRaises(ValueError):
            augmentation_options(dict(cfg, augmentation=CRISP), 0.8)

    def test_similarity_separates_brightness_from_byte_reuse(self):
        from analysis.augmentation import similarity

        rows = [dict(key="fabric", split="train", view=i) for i in range(5)]
        x = np.arange(16, dtype="uint8").reshape(4, 4, 1)
        images = np.stack([x, x + 4, 15 - x, x * 0, x])
        out = similarity(rows, images, {0, 1, 2, 3})
        self.assertEqual((out["slots"], out["at_or_above"], out["undefined"]), (3, 1, 1))
        self.assertEqual(out["nearest"]["slot"], 1)
        self.assertAlmostEqual(out["nearest"]["ncc"], 1.0)
        self.assertEqual(out["nearest"]["gray_mae"], 4)
        self.assertIsNone(similarity(rows, images, {0})["nearest"])
