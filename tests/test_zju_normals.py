"""Local fixtures for the destructive boundary of normal-pool preparation."""

import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import crisp_qwen.data.zju.normals as normals
from crisp_qwen.data.zju.cohort_ids import NORMAL_POOL
from crisp_qwen.generation.qwen.vae import VAE, add_vae, resolve_vae


class NormalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.native, self.small, self.backup = [Path(tmp.name) / k for k in ["large", "small", "backup"]]
        for root, size in ((self.native, 512), (self.small, 256)):
            folder = root / normals.POOL
            folder.mkdir(parents=True)
            for i in range(NORMAL_POOL):
                Image.new("L", (size, size), i).save(folder / f"{i}.jpg", quality=75)
        self.prev = {p.name: p.read_bytes() for p in (self.small / normals.POOL).iterdir()}

    def test_png_pool_uses_original_pixels_not_jpeg_or_file_bytes(self):
        for root in (self.native, self.small):
            for f in (root / normals.POOL).glob("*.jpg"):
                with Image.open(f) as image:
                    image.save(f.with_suffix(".png"))
                f.unlink()
        source = self.native / normals.POOL / "0.png"
        target = self.small / normals.POOL / "0.png"
        Image.linear_gradient("L").resize((512, 512)).save(source)
        with self.assertRaises(ValueError):
            normals.verify(self.native, self.small)
        normals.rebuild(self.native, self.small, self.backup)
        with Image.open(source) as im:
            expected = im.resize((256, 256), Image.Resampling.LANCZOS)
        with Image.open(target) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.tobytes(), expected.tobytes())
        expected.save(target, compress_level=0)
        self.assertEqual(normals.verify(self.native, self.small), NORMAL_POOL)

    def test_backup_quality_and_idempotence(self):
        self.assertEqual(len(normals.rebuild(self.native, self.small, self.backup)), NORMAL_POOL)
        self.assertEqual(normals.verify(self.native, self.small), NORMAL_POOL)
        self.assertEqual(normals.rebuild(self.native, self.small, self.backup.with_name("again")), [])
        reference = io.BytesIO()
        Image.new("L", (256, 256)).save(reference, "JPEG", quality=95)
        table = Image.open(reference).quantization
        for name, old in self.prev.items():
            self.assertEqual((self.backup / "before" / normals.POOL / name).read_bytes(), old)
            with Image.open(self.small / normals.POOL / name) as im:
                self.assertEqual(im.quantization, table)
        with self.assertRaises(FileExistsError):
            normals.rebuild(self.native, self.small, self.backup)

    def test_rollback_and_no_mixed_pool(self):
        with self.assertRaises(ValueError):
            normals.verify(self.native, self.small)
        with patch.object(normals, "verify", side_effect=RuntimeError("interrupted verification")):
            with self.assertRaises(RuntimeError):
                normals.rebuild(self.native, self.small, self.backup)
        self.assertEqual(
            {p.name: p.read_bytes() for p in (self.small / normals.POOL).iterdir()}, self.prev
        )
        with self.assertRaises(ValueError):
            normals.rebuild(self.native, self.small, self.small / "inside")

    def test_vae_default_cannot_adopt_old_cache(self):
        parser = argparse.ArgumentParser()
        add_vae(parser)
        self.assertEqual(parser.parse_args([]).vae, "texture-fix")
        stock = VAE(self.native, dict(kind="original"))
        fixed = VAE(self.small, dict(kind="texture-fix"))
        stock.check_cache({})
        fixed.check_cache(dict(vae=json.dumps(fixed.identity)))
        with self.assertRaises(ValueError):
            fixed.check_cache({})
        with self.assertRaises(ValueError):
            stock.check_cache(dict(vae=json.dumps(fixed.identity)))
        with patch.dict("os.environ", {"TEXTURE_FIX_VAE": str(self.backup)}):
            with self.assertRaises(FileNotFoundError):
                resolve_vae(self.native)
