"""Paired selection is shared across methods even when exactly one mask is invalid."""

import unittest
import numpy as np
from PIL import Image
from research.t2i.t2i_matched import joint_slots, validate_bitmap
from crisp_qwen.core.hashing import hash_bytes


def candidates(flags, start):
    return [dict(index=i, seed=start + i, valid=b) for i, b in enumerate(flags)]


class PairedMasks(unittest.TestCase):
    def test_different_rejections_never_shift_the_seed_pair(self):
        a = candidates([True, False, True, True], 900)
        b = candidates([True, True, False, True], 900)
        self.assertEqual(
            joint_slots(a, b, 900, 0),
            [
                dict(offset=0, index=0, seed=900),
                dict(offset=0, index=3, seed=903),
            ],
        )
        self.assertEqual(
            joint_slots(candidates([True], 904), candidates([True], 904), 900, 4),
            [dict(offset=4, index=0, seed=904)],
        )

    def test_missing_duplicate_or_reordered_draw_fails(self):
        a = candidates([True, True], 42)
        for b in [a[:-1], a[::-1], a[:1] * 2, candidates([True, True], 43)]:
            with self.assertRaises(ValueError):
                joint_slots(a, b, 42, 0)

    def test_threshold_and_validity_come_from_raw_candidate(self):
        x = np.zeros((16, 16), np.uint8)
        x[5, 5] = 230
        m = x > 229
        info = dict(area=1, valid=True, pixels=hash_bytes(m))
        raw = Image.fromarray(x)
        mask = Image.fromarray(m.astype("uint8") * 255)
        np.testing.assert_array_equal(validate_bitmap(raw, mask, info), m)
        for im, ma, r in [
            (mask, mask, dict(info, valid=False)),
            (raw, raw, info),
            (raw, mask, dict(info, area=0)),
        ]:
            with self.assertRaises(ValueError):
                validate_bitmap(im, ma, r)


class EditConditions(unittest.TestCase):
    def test_only_the_treatment_may_differ(self):
        from research.t2i.t2i_classify import match_slots

        row = dict(
            key="dent_0",
            category="bottle",
            label="dent",
            number=0,
            base="a.png",
            base_sha="pixels",
            base_file_sha="file",
            seed=100,
            mask_seed=1000,
            caption="caption",
            mask_sha="A",
            guide_sha="guideA",
        )
        other = dict(row, mask_sha="B", guide_sha="guideB")
        self.assertEqual(match_slots([row], [row]), match_slots([row], [other]))
        for field in ("base_sha", "seed", "mask_seed", "caption", "key", "category"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                match_slots([row], [dict(other, **{field: "changed"})])
        duplicate = [row, dict(row, key="dent_1", number=1, seed=101)]
        with self.assertRaises(ValueError):
            match_slots(duplicate, duplicate)


class PairedScores(unittest.TestCase):
    def test_equal_product_weights_within_each_seed(self):
        from research.t2i.t2i_ab_report import summaries

        pairs = []
        for c, xa, xb in [("grid", [1.0, 0.0], [0.0, 0.0]), ("leather", [0.0, 1.0], [0.5, 0.5])]:
            for s in [0, 1]:
                pairs.append(dict(category=c, seed=s, rule="final", A=100 * xa[s], B=100 * xb[s]))
        out = summaries(pairs, ["grid", "leather"], [0, 1])
        self.assertEqual(out[-1]["category"], "macro")
        self.assertEqual((out[-1]["A"], out[-1]["B"], out[-1]["difference"]), (50.0, 25.0, 25.0))
        self.assertEqual(out[-1]["sd_difference"], 0.0)
        self.assertAlmostEqual(out[0]["sd_A"], 50 * 2**0.5)
        for broken in (pairs[:-1], pairs + [pairs[-1]]):
            with self.assertRaises(ValueError):
                summaries(broken, ["grid", "leather"], [0, 1])

    def test_holdout_keeps_final_predictions_and_filters_by_index(self):
        from research.t2i.t2i_ab_report import compare

        truth = np.array([0, 1, 1])
        a = np.array([1, 0, 1])
        b = np.array([1, 1, 0])
        x = compare(truth, a, b, [0, 2])
        self.assertEqual(
            [x[k] for k in ("n", "correct_A", "correct_B", "only_A", "only_B")], [2, 1, 0, 1, 0]
        )
        with self.assertRaises(ValueError):
            compare(truth, a, b, [1, 1])
