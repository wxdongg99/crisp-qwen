"""The inference path accepts no real photograph or training label."""

import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_json
from research.m2m.generate import ROLES, resolve, synthesize


class TextOnlyPipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = argparse.Namespace(
            mask_seed=12, background_seed=88, edit_seed=97, attempts=2, threshold=0.5, periodic=None
        )

    def test_profile_binds_all_three_adapters(self):
        profile = self.root / "profile.json"
        meta = dict(schema="m2m-text-v1")
        for role in ROLES:
            p = self.root / (role + ".safetensors")
            p.write_bytes(role.encode())
            meta[role] = dict(text=role, file=p.name, sha256=digest(p))
        atomic_json(profile, meta)
        self.assertEqual(resolve(profile)[1]["edit"][1], "edit")
        p.write_bytes(b"drift")
        with self.assertRaisesRegex(ValueError, "Changed edit weights"):
            resolve(profile)

    def test_rejection_is_auditable_and_the_mark_comes_from_text(self):
        calls = []

        def draw(role, seed, image=None):
            calls.append((role, seed))
            if role == "shape":
                arr = np.zeros((256, 256, 3), np.uint8)
                if seed == 13:
                    arr[0, 1] = 128
                return Image.fromarray(arr)
            if role == "background":
                return Image.new("RGB", (256, 256), color=(34, 56, 78))
            self.assertEqual(image.getpixel((0, 0)), (34, 56, 78))
            self.assertEqual(image.getpixel((1, 0)), (255, 0, 255))
            return image

        r = synthesize(self.args, self.root, draw)
        self.assertTrue(r["valid"])
        self.assertEqual(calls, [("shape", 12), ("shape", 13), ("background", 88), ("edit", 97)])
        self.assertEqual([v["area"] for v in r["attempts"]], [0, 1])
        for name in ("shape-000", "shape-001", "mask", "guide", "background", "image"):
            self.assertTrue((self.root / (name + ".png")).is_file())

    def test_no_fallback_on_empty_shapes(self):
        def draw(role, seed, image=None):
            self.assertEqual(role, "shape")
            return Image.new("RGB", (256, 256))

        r = synthesize(self.args, self.root, draw)
        self.assertFalse(r["valid"])
        self.assertFalse((self.root / "image.png").exists())
        self.assertEqual(len(r["attempts"]), 2)
