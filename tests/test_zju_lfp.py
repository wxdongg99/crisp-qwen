import unittest

import numpy as np
import torch

from crisp_qwen.generation.qwen.views import augment, reduce_mask, region_losses, make_order


class LfpTests(unittest.TestCase):
    def test_preserves_identity_and_transforms_mask_together(self):
        mask = np.zeros((256, 256), bool)
        mask[4:32, 37:51] = True
        rgb = np.repeat((mask * 200).astype("uint8")[:, :, None], 3, 2)
        for i in range(24):
            im, m, _ = augment(rgb, mask, i, 23)
            self.assertTrue(m.any())
            self.assertTrue(np.array_equal(m, augment(rgb, mask, i, 23)[1]))
            self.assertGreater((((im[:, :, 0] > 100) & m).sum() / m.sum()), 0.90)
            if not i:
                np.testing.assert_array_equal(im, rgb)
                np.testing.assert_array_equal(m, mask)
        mask[:] = False
        mask[0, 255] = True
        for i in range(24):
            self.assertTrue(augment(rgb, mask, i, 2)[1].any())

    def test_reduction_preserves_area(self):
        m = torch.zeros(2, 1, 32, 32)
        m[0, 0, 0, 1] = 1
        m[1, 0, 4:6, 4:6] = 1
        out = reduce_mask(m)
        self.assertEqual(tuple(out.shape), (2, 256))
        self.assertEqual(float(out[0, 0]), 0.25)
        self.assertEqual(float(out[1, 34]), 1.0)
        torch.testing.assert_close(out.mean(1), m.flatten(1).mean(1))

    def test_loss_is_per_image_and_empty_support_falls_back(self):
        error = torch.tensor(
            [[[8.0], [2.0], [2.0], [2.0]], [[6.0], [6.0], [2.0], [2.0]]], requires_grad=True
        )
        mask = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        glob, fg, bg = region_losses(error, mask)
        torch.testing.assert_close(glob, torch.tensor([3.5, 4.0]))
        torch.testing.assert_close(fg, torch.tensor([8.0, 6.0]))
        torch.testing.assert_close(bg, torch.tensor([2.0, 2.0]))
        ((fg + bg) * 0.5).mean().backward()
        self.assertEqual(float(error.grad[0, 0, 0]), 0.25)
        for x in (0.0, 1.0):
            a, b, c = region_losses(error, mask * 0 + x)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a, c)

    def test_order_and_resume(self):
        steps = make_order(24, 24, 8000, 23)
        self.assertEqual(len(steps), 8000)
        self.assertEqual(steps[:1000], make_order(24, 24, 1000, 23))
        self.assertEqual(set(steps[:576]), set(range(576)))
        for i in range(0, 7992, 24):
            self.assertEqual(len({v // 24 for v in steps[i : i + 24]}), 24)


if __name__ == "__main__":
    unittest.main()


class VariablePanelTests(unittest.TestCase):
    def test_area_exact_and_global_objective_independent_of_partition(self):
        from crisp_qwen.generation.qwen.views import area_coverage
        from crisp_qwen.core.geometry import GRID, SIZE

        mask = torch.zeros((2, 1, SIZE, SIZE), dtype=torch.bool)
        mask[0, 0, 15, 15] = True
        mask[1, 0, 0:16, 16:32] = True
        area = area_coverage(mask)
        self.assertEqual(area.shape, (2, GRID * GRID))
        self.assertEqual(area[0, 0].item(), 1 / 256)
        self.assertEqual(area[1, 1].item(), 1)
        torch.testing.assert_close(area.mean(1), mask.float().mean((1, 2, 3)), atol=0, rtol=0)
        error = torch.arange(2 * GRID * GRID * 2).float().view(2, GRID * GRID, 2)
        self.assertTrue(
            torch.equal(region_losses(error, area)[0], region_losses(error, (area > 0).float())[0])
        )

    def test_single_defect_schedule_never_uses_validation(self):
        from crisp_qwen.data.spec import panel_for
        from crisp_qwen.generation.qwen.augment import crisp_plan
        from crisp_qwen.generation.qwen.views import validate_manifest, view_slots
        from crisp_qwen.generation.qwen.batches import training_schedule, validation_rows

        ids = [f"large_scratch_{i:04d}" for i in range(10)]
        unit = dict(category="part", label="large_scratch", train=ids[:3], val=ids[3:5], holdout=ids[5:])
        panel = panel_for(dict(unit=unit))
        steps = 11
        slots = view_slots(4, 23, steps, 1, panel=panel)
        rows = [dict(key=ids[i], split="train", view=v) for i, v in slots]
        n = len(rows)
        rows.extend(dict(key=k, split="val", view=0) for k in panel.val)
        meta = dict(
            unit=unit,
            views=4,
            seed=23,
            rows=rows,
            augmentation="crisp-v2",
            steps_per_pattern=steps,
            augment_probability=1,
        )
        self.assertEqual(validate_manifest(meta), n)
        order, _, _ = training_schedule(
            rows, 4, steps, 23, augmentation="crisp-v2", augment_probability=1, panel=panel
        )
        self.assertEqual([rows[i]["view"] for i in order], list(range(1, steps + 1)))
        self.assertTrue(all(i < n for i in order))
        self.assertEqual([r["key"] for _, r in validation_rows(rows, panel=panel)], ids[3:5])
        self.assertEqual(len(crisp_plan([], 4, 23, sources=3)[0]), 3)
        rows[0]["key"] = ids[-1]
        with self.assertRaises(ValueError):
            validate_manifest(meta)

    def test_area_cache_cannot_supervise_lfp(self):
        import importlib.util

        if importlib.util.find_spec("diffusers") is None:
            self.skipTest("Use the Qwen environment")
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from crisp_qwen.generation.qwen.train import load_cache
        from crisp_qwen.core.io import atomic_json
        from crisp_qwen.data.spec import ZJU_PANEL

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "inputs").mkdir()
            rows = [dict(key=k, split=s, view=0) for s in ("train", "val") for k in getattr(ZJU_PANEL, s)]
            atomic_json(root / "inputs/views.json", dict(projection="area", views=1, seed=23, rows=rows))
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                load_cache(SimpleNamespace(root=root, objective="lfp", tune="lora"))
