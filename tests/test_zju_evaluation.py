"""Downstream contracts. The full metric tests use the separate CRISP environment."""

import unittest
from importlib.util import find_spec

import numpy as np
import torch

from crisp_qwen.evaluation.zju.engine import predict
from crisp_qwen.data.zju.cohort_ids import HOLDOUT, VALIDATION, TRAIN
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.data.spec import REAL_IDS


class ClassifierContract(unittest.TestCase):
    def test_inference_keeps_row_order(self):
        rows = [dict(split=split) for split in ("val", "holdout", "normal", "filled")]
        net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        x = torch.arange(4, dtype=torch.float32)[:, None, None, None].expand(-1, 2, 2, 3)
        np.testing.assert_array_equal(predict(net, x, rows), np.repeat(np.arange(4)[:, None], 3, axis=1))


@unittest.skipUnless(find_spec("sklearn") and find_spec("scipy"), "Use the CRISP evaluation environment")
class EvaluationContract(unittest.TestCase):
    def test_last_two_thirds_preserve_negative_pool(self):
        from crisp_qwen.evaluation.zju.localization import check_test
        from crisp_qwen.evaluation.zju.panels import test_groups

        rows = [{"key": k, "split": s} for k, s in REAL_IDS.items() if s != "train"]
        split = test_groups(rows)
        self.assertEqual(len(REAL_IDS), TRAIN * 3)
        self.assertEqual(len(split["primary"]), HOLDOUT)
        self.assertEqual(len(split["legacy"]), VALIDATION + HOLDOUT)
        self.assertEqual({int(rows[i]["key"].split("_")[-1]) for i in split["legacy"]}, set(range(7, 19)))
        gt = np.zeros((2 * HOLDOUT + VALIDATION, SIZE, SIZE), bool)
        gt[: HOLDOUT + VALIDATION, 0, 0] = True
        check_test(range(len(gt)), gt, include_validation=True)
        with self.assertRaises(ValueError):
            check_test(range(len(gt)), gt)
        gt[HOLDOUT] = False
        with self.assertRaises(ValueError):
            check_test(range(len(gt)), gt, include_validation=True)

    def test_duplicate_and_swapped_cohort(self):
        from crisp_qwen.evaluation.zju.localization import check_test

        gt = np.zeros((2 * HOLDOUT, SIZE, SIZE), bool)
        gt[:HOLDOUT, 0, 0] = True
        check_test(range(len(gt)), gt)
        with self.assertRaises(ValueError):
            check_test([0] * len(gt), gt)
        with self.assertRaises(ValueError):
            check_test(range(len(gt)), gt[::-1])

    def test_edit_ap_on_an_exact_mask(self):
        from crisp_qwen.evaluation.zju.edits import diagnostics

        mask = np.zeros((SIZE, SIZE), bool)
        mask[10:20, 10:20] = True
        base = np.zeros((*mask.shape, 3), np.float32)
        image = base.copy()
        image[mask] = 255
        scores = diagnostics(image, np.ones(mask.shape) * 255, base, mask)
        self.assertEqual((scores["edit_ap"], scores["inside"], scores["outside"]), (1.0, 255.0, 0.0))
