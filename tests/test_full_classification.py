import unittest
import numpy as np
import torch

from crisp_qwen.evaluation.zju.prepare import (
    class_metrics,
    class_order,
    learning_rate,
    test_groups as groups,
)


class ClassificationTests(unittest.TestCase):
    def test_same_order_as_repeated_loader(self):
        torch.manual_seed(42)
        idx = class_order(40, 5, 8, 2)
        torch.manual_seed(42)
        loader = torch.utils.data.DataLoader(range(200), batch_size=8, shuffle=True, num_workers=0)
        ref = torch.stack([torch.stack(list(loader)) % 40 for _ in range(2)])
        self.assertTrue(torch.equal(idx, ref))
        self.assertFalse(torch.equal(idx[0], idx[1]))
        for epoch in idx:
            self.assertEqual(torch.bincount(epoch.flatten()).tolist(), [5] * 40)

    def test_schedule(self):
        p = dict(lr=1e-4, milestones=[32, 36], gamma=0.2)
        np.testing.assert_allclose(
            [learning_rate(p, i) for i in range(40)], [1e-4] * 32 + [2e-5] * 4 + [4e-6] * 4
        )

    def test_confusion_orientation_and_missing_predictions(self):
        x = class_metrics(np.array([0, 1, 2, 3, 0, 1, 2, 3]), np.zeros(8, int))
        self.assertEqual(x["confusion"], [[2, 0, 0, 0]] * 4)
        self.assertEqual(x["accuracy"], 0.25)
        self.assertEqual(x["macro_f1"], 0.1)
        self.assertEqual(x["recall"], [1.0, 0.0, 0.0, 0.0])

    def test_real_and_diagnostic_denominators(self):
        rows = [
            dict(split=s) for s in ["holdout"] * 36 + ["val"] * 12 + ["normal"] * 36 + ["filled"] * 36
        ]
        parts = groups(rows)
        self.assertEqual(
            {k: len(v) for k, v in parts.items()},
            {"primary": 36, "legacy": 48, "normal": 36, "filled": 36},
        )
        self.assertTrue(set(parts["primary"]).issubset(set(parts["legacy"])))
        self.assertFalse(set(parts["primary"]) & set(parts["normal"]))

    def test_area_groups_share_all_normals_and_cut_at_twenty_percent(self):
        from crisp_qwen.evaluation.zju.localization import area_ap
        from crisp_qwen.core.metrics import pixel_ap

        gt = np.zeros((4, 2, 5), dtype=bool)
        gt[0, 0, :2] = True
        gt[1, 0, :3] = True
        scores = np.arange(gt.size).reshape(gt.shape)
        values = area_ap(gt, scores)
        for key, ids in (("small_ap", [0, 2, 3]), ("large_ap", [1, 2, 3])):
            self.assertEqual(values[key], pixel_ap(gt[ids], scores[ids]))
