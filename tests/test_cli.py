"""Check actual CLI parsers in-process, with offline settings and no model weights."""

import importlib
import importlib.util
import io
import os
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# In the Qwen interpreter discover all entry points automatically. Also exercise
# downstream programs in the interpreter used for the actual scores.
DOWNSTREAM = {
    "analyze_zju_sizes",
    "audit_zju_backgrounds",
    "cache_zju_bank_lfp",
    "eval_zju_lfp",
    "ldm_control",
    "review_zju_tail",
    "score_zju_edits",
    "train_zju_classifier",
    "verify_zju_classifier",
    "verify_zju_full",
    "verify_zju_pilot",
    "zju_cfg_gallery",
    "zju_classification",
    "zju_full_bank",
    "zju_full_detector",
    "zju_localization_probe",
    "zju_maskbank",
    "zju_probe_data",
    "zju_sets",
    "summarize_zju_mixed",
}


class EntryPoints(unittest.TestCase):
    def help(self, path):
        output = io.StringIO()
        with patch.object(sys, "argv", [str(path), "--help"]), redirect_stdout(output):
            with self.assertRaises(SystemExit) as exc:
                runpy.run_path(str(path), run_name="__main__")
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("usage:", output.getvalue())

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    def test_import_and_help(self):
        modules = {p.stem: p for p in (ROOT / "scripts").glob("*.py")}
        self.assertFalse(DOWNSTREAM - modules.keys())
        for name, path in sorted(modules.items()):
            if sys.version_info < (3, 11) and name not in DOWNSTREAM:
                continue
            with self.subTest(module=name):
                if name == "zju_warp" and importlib.util.find_spec("triton") is None:
                    self.skipTest("The optional CUDA warp requires Triton")
                importlib.import_module(name)
                if "__main__" in path.read_text(encoding="utf-8"):
                    self.help(path)

    def test_vae_commands(self):
        self.help(ROOT / "analysis" / "mixed.py")
        self.help(ROOT / "analysis" / "validation.py")
        names = (
            ["metrics", "plot", "report"]
            if sys.version_info < (3, 11)
            else ["reconstruct", "replay", "report", "metrics"]
        )
        for name in names:
            with self.subTest(module=name):
                self.help(ROOT / "analysis" / "vae" / (name + ".py"))
