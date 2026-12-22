"""Cheap repository invariants shared by the local checks and the CI job."""

import ast
import os
import re
import tempfile
import unittest
from pathlib import Path

from crisp_qwen.core.io import ROOT, default_path


class RepositoryTests(unittest.TestCase):
    def test_diffusers_boundary_and_runtime_checks(self):
        for folder in ("src", "scripts", "analysis", "tests", "research"):
            for path in (ROOT / folder).rglob("*.py"):
                if "archive" in path.relative_to(ROOT).parts:
                    continue
                with self.subTest(file=path.relative_to(ROOT)):
                    tree = ast.parse(
                        path.read_text(encoding="utf-8"), filename=str(path), feature_version=8
                    )
                    for node in ast.walk(tree):
                        if folder != "tests" and isinstance(node, ast.Assert):
                            self.fail(f"Runtime check disabled by -O at {path}:{node.lineno}")
                        if path == ROOT / "src/crisp_qwen/generation/qwen/compat.py":
                            continue
                        if isinstance(node, ast.ImportFrom) and node.module:
                            imported = [node.module]
                        elif isinstance(node, ast.Import):
                            imported = [item.name for item in node.names]
                        else:
                            continue
                        for name in imported:
                            if name.startswith("diffusers.") and name != "diffusers.utils":
                                self.fail(f"Route {name} through qwen_compat.py")

    def test_dependency_pin_matches_vendored_source(self):
        pin = re.search(r"diffusers @ git\+.*@([0-9a-f]{40})\b", (ROOT / "requirements.txt").read_text())
        self.assertIsNotNone(pin)
        self.assertIn(pin[1], (ROOT / "third_party/diffusers/UPSTREAM.md").read_text())

    def test_defaults_outside_checkout(self):
        here = Path.cwd()
        try:
            os.chdir(ROOT)
            self.assertEqual(default_path("outputs/example"), "outputs/example")
            with tempfile.TemporaryDirectory() as tmp:
                os.chdir(tmp)
                self.assertEqual(Path(default_path("outputs/example")), ROOT / "outputs/example")
        finally:
            os.chdir(here)

    def test_no_optimized_away_validation(self):
        from PIL import Image
        from crisp_qwen.evaluation.zju.edits import pixels

        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "small.png"
            Image.new("RGB", (1, 1)).save(wrong)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                pixels(wrong)

    def test_document_links(self):
        for path in [
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "analysis/README.md",
            *(ROOT / "docs").glob("*.md"),
            *(ROOT / "results").rglob("*.md"),
            ROOT / "historical/README.md",
            ROOT / "analysis/mvtec_transfer/README.md",
        ]:
            for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
                if link.startswith(("https://", "http://", "#", "/", "mailto:")):
                    continue
                with self.subTest(document=path.name, target=link):
                    self.assertTrue((path.parent / link.split("#")[0]).exists())
