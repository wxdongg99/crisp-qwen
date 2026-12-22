"""A mask index fixes the normal image before sampling, batching and sharding."""

import unittest
from collections import Counter

from crisp_qwen.data.zju.bank import base_rotation, validate_rotation
from crisp_qwen.data.zju.cohort_ids import CLASSES


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.owners = {str(i) + ".jpg": CLASSES[i // 4] for i in reversed(range(16))}

    def rows(self, mode):
        pools = base_rotation(self.owners, mode)
        result = []
        for label in CLASSES:
            for number in range(500):
                pool = pools[label]
                name = pool[number % len(pool)]
                result.append(
                    dict(
                        base=name,
                        base_sha="sha-" + name,
                        label=label,
                        number=number,
                        base_mode=mode,
                        base_pattern=self.owners[name],
                    )
                )
        return result

    def test_mixed_matches_ldm_default_rotation(self):
        pools = base_rotation(self.owners)
        for pool in pools.values():
            self.assertEqual(pool, [f"{i}.jpg" for i in range(16)])
        rows = self.rows("mixed")
        self.assertEqual(validate_rotation(rows), "mixed")
        self.assertEqual(Counter(Counter(r["base_sha"] for r in rows).values()), {128: 4, 124: 12})
        self.assertEqual(sum(r["label"] == r["base_pattern"] for r in rows), 500)
        for label in CLASSES:
            per_label = Counter(r["base"] for r in rows if r["label"] == label)
            self.assertEqual(per_label, Counter(r["base"] for r in rows[:500]))

    def test_historical_bank(self):
        rows = self.rows("matched")
        self.assertEqual(validate_rotation(rows), "matched")
        for r in rows:
            self.assertEqual(r.pop("base_pattern"), r["label"])
            r.pop("base_mode")
        self.assertEqual(validate_rotation(rows), "matched")

    def test_reject_swapped_indices_and_cross_mode_reuse(self):
        rows = self.rows("mixed")
        rows[0]["number"], rows[1]["number"] = 1, 0
        with self.assertRaises(ValueError):
            validate_rotation(rows)
        rows = self.rows("mixed")
        rows[0]["base_mode"] = "matched"
        with self.assertRaises(ValueError):
            validate_rotation(rows)

    def test_reject_incomplete_or_ambiguous_inputs(self):
        with self.assertRaises(ValueError):
            base_rotation({"1.jpg": CLASSES[0]})
        rows = self.rows("mixed")
        rows[16]["base_sha"] = "changed"
        with self.assertRaises(ValueError):
            validate_rotation(rows)
        with self.assertRaises(ValueError):
            validate_rotation(rows[1:])
