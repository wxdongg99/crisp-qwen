"""Check that a LoRA-only evaluation cannot silently resume a different run."""

from tests import require_qwen

require_qwen()


import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from qwen_pilot import check_launch, modes_for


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
            (d / "manifest.json").write_text("[]")
            w = d / "pytorch_lora_weights.safetensors"
            w.write_bytes(b"first")
            a = SimpleNamespace(
                data=d,
                dest=d / "out",
                model="demo",
                steps=40,
                seeds=[42, 43],
                tokens=None,
                adapter=d,
                resume=False,
                only_lora=True,
            )
            check_launch(a)
            record = json.loads((a.dest / "launch.json").read_text())
            self.assertTrue(record["only_lora"])
            a.resume = True
            check_launch(a)
            a.only_lora = False
            with self.assertRaises(ValueError):
                check_launch(a)
            a.only_lora = True
            w.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_launch(a)
