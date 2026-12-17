"""Check that a LoRA-only evaluation cannot silently resume a different run."""

from tests import require_qwen

require_qwen()


import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest.mock import patch
from PIL import Image
from zju_vae import VAE
import unittest
from qwen_pilot import main, modes_for


class EvaluationTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(modes_for(False, False), ("qwen", "lora"))
        self.assertEqual(modes_for(True, False), ("tokens",))
        self.assertEqual(modes_for(False, True), ("lora",))
        with self.assertRaises(ValueError):
            modes_for(True, True)

    def test_resume_only_same_adapter_and_mode(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            pair = d / "pairs/k"
            pair.mkdir(parents=True)
            Image.new("RGB", (256, 256)).save(pair / "guide.png")
            (d / "manifest.json").write_text(json.dumps([dict(key="k", split="val", caption="test")]))
            weights = d / "pytorch_lora_weights.safetensors"
            weights.write_bytes(b"first")
            dest = d / "out"

            def execute(spec, jobs, run):
                for job in jobs:
                    for _, records in job.settings:
                        for record in records:
                            run.save(Image.new("RGBA", (256, 256)), record)

            def launch(*options):
                args = [
                    "qwen_pilot.py",
                    "--data",
                    str(d),
                    "--adapter",
                    str(d),
                    "--dest",
                    str(dest),
                    *options,
                ]
                with patch.object(sys, "argv", args), patch(
                    "qwen_pilot.resolve_vae", return_value=VAE(d, {"kind": "texture-fix"})
                ), patch("zju_render._execute", side_effect=execute):
                    main()

            launch("--only-lora")
            header = json.loads((dest / "run.json").read_text())
            self.assertEqual((header["version"], header["adapter"]), (2, "lora"))
            self.assertTrue(header["identity"]["only_lora"])
            launch("--only-lora", "--resume")
            with self.assertRaises(ValueError):
                launch("--resume")
            weights.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                launch("--only-lora", "--resume")
