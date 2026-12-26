"""CPU invariants for the text-only and reference-conditioned M2M experiments."""

import importlib.util
import unittest

import numpy as np

TORCH = importlib.util.find_spec("torch") is not None
SCIPY = importlib.util.find_spec("scipy") is not None
if TORCH:
    import torch
    from research.m2m import anchor, paired
if SCIPY:
    from research.m2m import references as refs


@unittest.skipUnless(TORCH, "Qwen or evaluation environment")
class TestPairedFlows(unittest.TestCase):
    def test_noise_cancels_at_all_times(self):
        g = torch.Generator().manual_seed(36)
        x, b, eps = torch.randn(3, 4, 16, 2, generator=g)
        sigma = torch.tensor([0, 0.125, 0.875, 1])
        p, q = paired.paired_inputs(x, b, eps, sigma)
        torch.testing.assert_close(p - q, (1 - sigma[:, None, None]) * (x - b))
        torch.testing.assert_close(q[-1], eps[-1])
        fm, r = paired.velocity_losses(eps - x, eps - b, x, b, eps)
        self.assertEqual(float(fm), 0)
        torch.testing.assert_close(r, torch.zeros_like(r))
        _, error = paired.velocity_losses(eps - x + 1, eps - b - 1, x, b, eps)
        torch.testing.assert_close(error, torch.full_like(r, -2))

    def test_spatial_objective_has_the_right_null_spaces(self):
        weight = torch.ones(1, 1, 4, 4)
        c = torch.ones(1, 16, 2)
        v = torch.arange(4.0).repeat(4).view(1, 16, 1)
        self.assertEqual([float(k) for k in paired.spatial_losses(c, weight)], [1, 0, 0])
        _, first, second = paired.spatial_losses(v, weight)
        self.assertGreater(float(first), 0)
        self.assertEqual(float(second), 0)
        z = v.square().requires_grad_(True)
        self.assertGreater(float(paired.spatial_losses(z, weight)[2]), 0)
        paired.residual_loss(z, weight).backward()
        self.assertTrue(torch.isfinite(z.grad).all() and z.grad.any())

    def test_every_small_mark_survives(self):
        x = torch.zeros(2, 256, 256, dtype=torch.bool)
        x[0, 0, 0] = True
        x[1, -1, -1] = True
        w = paired.footprint(x, 16)
        self.assertEqual(int((w == 1).sum()), 2)
        self.assertEqual(int((w == 0.25).sum()), 6)
        with self.assertRaises(ValueError):
            paired.footprint(x.float(), 16)
        with self.assertRaises(ValueError):
            paired.paired_inputs(x, x, x, torch.zeros(1))

    def test_kinematics_on_irregular_solver_grid(self):
        x = torch.arange(6.0).reshape(1, 3, 2)
        deviation = anchor.blind_innovation(x, x + 1, x + 4, (0.25, 0.75))
        torch.testing.assert_close(deviation, torch.zeros_like(x))
        mask = torch.zeros(1, 3, 1, dtype=torch.bool)
        stable = anchor.trust([x] * 3, (0.25, 0.75), mask)
        spiky = anchor.trust([x, -x, x], (0.25, 0.75), mask)
        self.assertTrue(torch.isfinite(stable).all())
        self.assertTrue(torch.all(stable >= spiky))

    def test_reference_euler_endpoint_and_order(self):
        z = torch.full((1, 64, 2), 2.0)
        ref = torch.ones_like(z)
        mask = torch.zeros(1, 16, 16, dtype=torch.bool)
        mask[:, 0, 0] = True
        times = torch.tensor([1.0, 0.6, 0.3, 0.1, 0.0])
        with self.assertRaises(ValueError):
            anchor.Anchor(ref, mask, times.flip(0))
        for policy in ("temporal", "value", "shifted", "fixed-ring", "static"):
            op = anchor.Anchor(ref, mask, times, policy=policy, strength=1)
            with self.assertRaises(ValueError):
                op.update(1, z, z, z)
            for i in range(4):
                next_z = op.update(i, z, torch.zeros_like(z), z)
                self.assertTrue(torch.equal(next_z[:, 0], z[:, 0]))
                if i < 2:
                    self.assertTrue(torch.equal(next_z, z))
            self.assertTrue(torch.equal(next_z[:, -1], ref[:, -1]))
            self.assertTrue(torch.isfinite(next_z).all())

    def test_disabled_is_bitwise_noop(self):
        x = torch.ones(1, 16, 4, dtype=torch.bfloat16)
        mask = torch.ones((1, 8, 8), dtype=torch.bool)
        for s in (0.0, 1.0):
            a = anchor.Anchor(x + 1, mask, torch.tensor([1.0, 0.3, 0.2, 0.05, 0.0]), strength=s)
            for i in range(4):
                self.assertTrue(torch.equal(a.update(i, x, x, x), x))


@unittest.skipUnless(SCIPY, "Requires the evaluation environment")
class TestBlindReferences(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.photo = rng.integers(90, 110, size=(24, 24, 3), dtype="uint8")
        self.mask = np.zeros((24, 24), bool)
        self.mask[10:14, 10:14] = True
        self.draws = np.full((4, 24, 24, 3), 110, dtype="uint8")
        self.repairs = refs.feather(self.photo, self.mask, self.draws, 8)

    def test_telescope(self):
        image = self.photo.astype("f")
        np.testing.assert_allclose(refs.bands(image).sum(0), image, atol=1e-5)

    def test_blind_core_and_trusted_exterior(self):
        e = refs.evidence(self.photo, self.mask, self.repairs, 8)
        level = refs.calibrate([e])
        x = self.photo.copy()
        x[self.mask] = 255
        other = refs.evidence(x, self.mask, self.repairs, 8)
        for policy in ("adaptive", "shuffled", "coarse", "common"):
            a = refs.restore(e, level, policy=policy)
            np.testing.assert_array_equal(a, refs.restore(other, level, policy=policy))
            outside = (~self.mask) & ~e.ring
            np.testing.assert_array_equal(a[:, outside], self.repairs[:, outside])
        x = self.repairs.copy()
        x[0, 0, 0, 1] = 170
        with self.assertRaises(ValueError):
            refs.evidence(self.photo, self.mask, x, 8)
        with self.assertRaises(ValueError):
            refs.restore(e, level, policy="unknown")

    def test_identical_reconstructions_and_finite_calibration(self):
        h = np.stack([self.photo] * 4)
        e = refs.evidence(self.photo, self.mask, h, 8)
        levels = refs.calibrate([e])
        self.assertTrue(np.isfinite(levels).all())
        np.testing.assert_array_equal(refs.restore(e, levels), h)
        with self.assertRaises(ValueError):
            refs.calibrate([])


@unittest.skipUnless(SCIPY, "Requires the evaluation environment")
class TextureTests(unittest.TestCase):
    def test_blind_texture_orders(self):
        from research.m2m.texture import correct

        mask = np.zeros((48, 48), bool)
        mask[18:25, 22:26] = True
        base = np.full((48, 48, 3), 80, dtype=np.uint8)
        y = base + 18
        y[mask] = (60, 220, 10)
        for rule in ("unit", "scalar", "multiscale", "shifted", "ordinary"):
            z, scale = correct(y, base, mask, base + 18, rule)
            np.testing.assert_array_equal(z[mask], y[mask])
            self.assertTrue(np.isfinite(scale).all())
            self.assertTrue(np.all(scale <= 1) and np.all(scale >= 0))
            self.assertLess(float(z[0, 0].mean()), 82)
        z, g = correct(y, base, mask, base, "scalar", margin=100)
        self.assertEqual(float(g[0]), 0)
        np.testing.assert_array_equal(z, y)

    def test_cli_rejects_another_base_and_preserves_outputs(self):
        from research.m2m.__main__ import main
        import tempfile
        from pathlib import Path
        from PIL import Image
        from crisp_qwen.core.hashing import digest
        from crisp_qwen.core.io import atomic_json

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r = out / "ref"
            r.mkdir()
            Image.new("RGB", (256, 256), color=(50, 50, 50)).save(out / "base.png")
            Image.new("RGB", (256, 256), color=(60, 60, 60)).save(r / "image.png")
            y = np.full((256, 256, 3), 60, np.uint8)
            y[0, 0] = 128
            Image.fromarray(y).save(out / "draw.png")
            m = np.zeros((256, 256), np.uint8)
            m[0, 0] = 1
            Image.fromarray(m).save(out / "mask.png")
            atomic_json(
                r / "record.json",
                dict(action="reference", base=digest(out / "base.png"), output=digest(r / "image.png")),
            )
            args = [
                "compensate",
                "--reference",
                str(r),
                "--base",
                str(out / "base.png"),
                "--image",
                str(out / "draw.png"),
                "--mask",
                str(out / "mask.png"),
                "--out",
                str(out / "result"),
            ]
            main(args)
            with Image.open(out / "result/image.png") as img:
                self.assertEqual(img.getpixel((0, 0)), (128, 128, 128))
                self.assertEqual(img.getpixel((100, 100)), (50, 50, 50))
            with self.assertRaises(FileExistsError):
                main(args)
            args[-1] = str(out / "other")
            args[4] = str(out / "draw.png")
            with self.assertRaisesRegex(ValueError, "Other background"):
                main(args)
            self.assertFalse((out / "other").exists())


@unittest.skipUnless(SCIPY and importlib.util.find_spec("cv2"), "Requires SciPy and OpenCV")
class LatticeTests(unittest.TestCase):
    def test_constant_and_striped_backgrounds_pass_through(self):
        from research.m2m.lattice import correct_normal

        a = np.zeros((256, 256, 3), dtype="uint8")
        for amplitude in (0, 80):
            a[:] = np.rint(127 + amplitude * np.cos(np.arange(256) * np.pi / 8))[None, :, None]
            y, report = correct_normal(a)
            self.assertFalse(report["accepted"])
            np.testing.assert_array_equal(y, a)
        with self.assertRaises(ValueError):
            correct_normal(a[:64])

    def test_opposed_neighbors_repair_a_blank_grid(self):
        from research.m2m.lattice import correct_normal

        y, x = np.mgrid[:256, :256]
        wire = 128 + 45 * np.cos(x * np.pi / 12) + 45 * np.cos(y * np.pi / 12)
        target = np.repeat(np.rint(wire).astype("uint8")[:, :, None], 3, axis=2)
        damaged = target.copy()
        damaged[109:123, 109:123] = 25
        restored, meta = correct_normal(damaged)
        self.assertTrue(meta["accepted"])
        self.assertLess(
            np.abs(restored[109:123, 109:123].astype("f") - target[109:123, 109:123]).mean(), 25
        )
        np.testing.assert_array_equal(damaged[109:123, 109:123], 25)
