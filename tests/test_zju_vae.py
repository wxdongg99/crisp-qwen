"""Numerical tests for the P0 spectral diagnostics, independent of the model weights."""

import unittest

import numpy as np
from analysis.vae.metrics import regions, spectrum, spectrum_fast
from analysis.vae.report import paired


class GridTest(unittest.TestCase):
    def test_known_frequency_and_phase(self):
        y, x = np.indices((64, 64))
        field = 8 + 2.5 * (-1.0) ** (x + y) + 3 * (-1.0) ** x
        s = spectrum(field)
        self.assertAlmostEqual(s["amplitude"], 2.5)
        self.assertAlmostEqual(s["energy"], 6.25)
        self.assertAlmostEqual(s["stripes"], 9)
        self.assertAlmostEqual(s["nearby"], 0)
        self.assertAlmostEqual(spectrum_fast(field), 2.5)
        self.assertAlmostEqual(spectrum(np.roll(field, 1, axis=0))["phase"], -2.5)

    def test_local_phase_cancellation(self):
        y, x = np.indices((64, 64))
        field = (-1.0) ** (x + y) * np.where(x < 32, -1, 1)
        self.assertEqual(spectrum(field)["amplitude"], 0)
        self.assertEqual(spectrum(field)["tile_rms"], 1)

    def test_fft_energy_matches_direct(self):
        x = np.random.default_rng(42).normal(size=(64, 64))
        e = np.abs(np.fft.fftshift(np.fft.fft2(x) / x.size)) ** 2
        self.assertAlmostEqual(spectrum(x)["energy"], e[0, 0])
        window = np.roll(e, (4, 4), axis=(0, 1))[:9, :9]
        self.assertAlmostEqual(spectrum(x)["nearby"], (window.sum() - e[0, 0]) / 80)

    def test_mask_and_per_image_averages(self):
        m = np.eye(4, dtype=bool)
        rec = np.broadcast_to(np.where(m, 2.0, 1.0), (3, 4, 4))
        scores = regions(rec, np.zeros((4, 4)), m, m.astype(float))
        self.assertEqual(scores["fg_mae"], 2)
        self.assertEqual(scores["bg_mae"], 1)
        self.assertEqual(scores["fg_lpips"], 1)
        self.assertAlmostEqual(scores["fg_psnr"], 20 * np.log10(255 / 2))

    def test_invalid_pairs(self):
        a = [dict(key="a", s=1), dict(key="b", s=2)]
        with self.assertRaises(ValueError):
            list(paired(a, a[::-1], ["s"]))
