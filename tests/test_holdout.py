"""Render all detectors on the same quantitative scale and keep real pixel joins explicit."""

import base64
import io
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from PIL import Image

spec = spec_from_file_location("holdout", Path(__file__).resolve().parents[1] / "analysis/holdout.py")
viewer = module_from_spec(spec)
spec.loader.exec_module(viewer)


class HoldoutTests(unittest.TestCase):
    def decode(self, values):
        encoded = viewer.raster(np.array([values]), viewer.COLORS)
        with Image.open(io.BytesIO(base64.b64decode(encoded.split(",")[1]))) as image:
            return np.asarray(image.convert("RGB"))[0]

    def test_palette_does_not_stretch_individual_maps(self):
        scores = self.decode([0.0, 0.2, 1.0])
        self.assertEqual(bytes(scores[0]).hex(), viewer.COLORS[0][1:])
        self.assertEqual(bytes(scores[-1]).hex(), viewer.COLORS[-1][1:])
        np.testing.assert_array_equal(self.decode([0.2, 0.2])[0], scores[1])
        np.testing.assert_array_equal(self.decode([False, True]), scores[[0, 2]])

    def test_refuse_invalid_maps(self):
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.assertRaisesRegex(ValueError, "pixel scores"):
                self.decode([0.4, value])
