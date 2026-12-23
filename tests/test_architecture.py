"""Source dependencies, supported extension points and stable operator commands."""

import ast
import hashlib
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from crisp_qwen.core.io import ROOT, read
from crisp_qwen.workflow.registry import LAYOUTS
from crisp_qwen.workflow.snapshot import sources
from crisp_qwen.workflow.provenance import revision


def imports(path):
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.ImportFrom):
            if n.level:
                raise AssertionError(f"Use absolute imports in {path}")
            yield n.module or ""
            for symbol in n.names:
                yield f"{n.module}.{symbol.name}"
        elif isinstance(n, ast.Import):
            for alias in n.names:
                yield alias.name


class Architecture(unittest.TestCase):
    def test_layers_and_cycles_including_lazy_imports(self):
        allowed = {
            "core": set(),
            "data": {"core"},
            "generation": {"core", "data"},
            "evaluation": {"core", "data"},
            "workflow": {"core", "data"},
            "cli": {"core", "data", "generation", "evaluation", "workflow"},
        }
        files = {
            ".".join(f.relative_to(base).with_suffix("").parts): f
            for base, folder in ((ROOT / "src", "crisp_qwen"), (ROOT, "research"))
            for f in (base / folder).rglob("*.py")
        }
        graph = {}
        for module, path in files.items():
            deps = set(imports(path))
            graph[module] = deps & files.keys()
            if not module.startswith("crisp_qwen.") or module == "crisp_qwen.__init__":
                continue
            layer = module.split(".")[1]
            for ref in deps:
                self.assertNotIn(
                    ref.split(".")[0], {"research", "historical", "analysis", "scripts"}, module
                )
                if not ref.startswith("crisp_qwen."):
                    continue
                other = ref.split(".")[1]
                if layer == "workflow" and other in ("evaluation", "generation"):
                    self.assertIn("spec", ref.split("."), ref)
                else:
                    self.assertIn(other, allowed[layer] | {layer}, (module, ref))
        done = set()

        def visit(name, chain):
            self.assertNotIn(name, chain, chain + [name])
            if name in done:
                return
            for dep in graph[name]:
                visit(dep, chain + [name])
            done.add(name)

        for name in graph:
            visit(name, [])

    def test_orchestration_without_torch(self):
        code = """import sys
sys.modules['torch']=None
from crisp_qwen.workflow import entry
from crisp_qwen.workflow.registry import LAYOUTS
for component in LAYOUTS.values():
    component.modules()
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            check=True,
            cwd=ROOT,
            env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        )

    def test_new_options_and_missing_generator_scripts_fail_closed(self):
        from argparse import Namespace
        from unittest.mock import patch
        from crisp_qwen.workflow.settings import identity
        from crisp_qwen.workflow.stages import Experiment
        from crisp_qwen.workflow.plan import Plan

        with self.assertRaisesRegex(ValueError, "rank"):
            identity(Namespace(rank=32))
        parts = LAYOUTS["anomalydiffusion"]
        plan = Plan(
            dict(
                spec={"layout": "anomalydiffusion"},
                labels=["a"],
                method="copy",
                steps=1,
                category="widget",
                samples=1,
                seeds=[7],
                batch=1,
                scale=3,
                render_steps=2,
                augmentation="legacy",
                projection="area",
            )
        )
        with patch.object(
            parts.generator,
            "scripts",
            tuple(s for s in parts.generator.scripts if s != "verify_lfp_training"),
        ):
            with self.assertRaisesRegex(ValueError, "verify_lfp_training"):
                Experiment(ROOT, plan)

    def test_registry_rejects_missing_or_empty_format(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from crisp_qwen.workflow.registry import resolve, Components

        for attr, name in (
            ("dataset", "UNIT_FORMAT"),
            ("evaluator", "unit_format"),
            ("generator", "unit_format"),
        ):
            for value in ({}, {name: None}, {name: ""}, {name: " "}):
                with self.subTest(attr=attr, value=value):
                    missing = SimpleNamespace(__name__="missing", **value)
                    with (
                        patch.object(Components, attr, missing, create=True)
                        if attr != "generator"
                        else patch.dict("crisp_qwen.workflow.registry.GENERATORS", {"missing": missing})
                    ):
                        spec = {"layout": "anomalydiffusion"}
                        if attr == "generator":
                            spec["generator"] = "missing"
                        with self.assertRaisesRegex(ValueError, "format"):
                            resolve(spec)

    def test_registry_and_source_boundaries(self):
        for name, item in LAYOUTS.items():
            for module, methods in (
                (item.dataset, ["configure", "jobs", "units"]),
                (item.generator, ["cache", "train", "render"]),
                (item.evaluator, ["initialize", "evaluate", "report", "configure"]),
                (item.executor, ["group"]),
            ):
                for method in methods:
                    self.assertTrue(callable(getattr(module, method)))
            paths = sources(ROOT, item, "area", None)
            self.assertTrue(all(f"scripts/{f}.py" in paths for f in item.scripts))
            self.assertFalse(any(s.startswith("research/") or s.startswith("analysis/") for s in paths))
            if name == "anomalydiffusion":
                for file in paths:
                    self.assertFalse(file.startswith("src/crisp_qwen/evaluation/zju/"), file)
                    self.assertNotIn(
                        Path(file).name,
                        {
                            "private.py",
                            "tail.py",
                            "joint.py",
                            "routed.py",
                            "muon.py",
                            "tokens.py",
                            "sets.py",
                        },
                    )

    def test_optional_crisp_pin_checks_the_actual_revision(self):
        from unittest.mock import patch
        from crisp_qwen.workflow.provenance import revisions

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    tmp,
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=test@invalid.example",
                    "commit",
                    "--allow-empty",
                    "-qm",
                    "input",
                ],
                check=True,
            )
            sha = subprocess.check_output(["git", "-C", tmp, "rev-parse", "HEAD"], text=True).strip()
            with patch.dict(os.environ, CRISP_REPO=tmp, CRISP_COMMIT=sha):
                self.assertEqual(revisions()["crisp"]["commit"], sha)
                os.environ["CRISP_COMMIT"] = "0" * 40
                with self.assertRaisesRegex(ValueError, "CRISP_COMMIT"):
                    revisions()

    def test_no_repository_is_valid_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "file.py"
            path.write_text("x=1")
            old = revision(folder, ["*.py"])
            self.assertIsNone(old["commit"])
            self.assertIsNone(old["dirty"])
            path.write_text("x=2")
            self.assertNotEqual(old["source_sha"], revision(folder, ["*.py"])["source_sha"])

    def test_golden_dry_runs(self):
        for label, item in read(ROOT / "tests/plans.json").items():
            with self.subTest(label=label):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(ROOT / "scripts/experiment.py"),
                        "--run",
                        "/planned/experiment",
                        "--gpus",
                        "0,1",
                        "--dry-run",
                        *item["args"],
                    ],
                    env=dict(
                        os.environ,
                        QWEN_PYTHON="/env/qwen",
                        CRISP_PYTHON="/env/crisp",
                        ZJU_RAW="/planned/raw",
                        ZJU_NATIVE="/planned/native",
                        ZJU_SMALL="/planned/small",
                        ZJU_MASKS="/planned/masks",
                    ),
                    text=True,
                    capture_output=True,
                    check=True,
                )
                data = result.stdout.replace(str(ROOT), "<repo>")
                self.assertEqual(len(data.splitlines()), item["jobs"])
                layout = "anomalydiffusion" if "--dataset" in item["args"] else "zju"
                used = set(re.findall(r"/scripts/(\w+)\.py", data))
                self.assertLessEqual(used, set(LAYOUTS[layout].scripts))
                self.assertEqual(hashlib.sha256(data.encode()).hexdigest(), item["sha256"], data)

    def test_legacy_plans_keep_their_original_selection_semantics(self):
        from crisp_qwen.workflow.migrations import migrate
        from crisp_qwen.workflow.plan import Plan

        legacy = {"steps": 2}
        current = {"steps": 2, "seeds": [1], "code": {"qwen": {}}}
        self.assertFalse(Plan(migrate(legacy)).seeded)
        parsed = Plan(migrate(current))
        parsed.seeds.append(5)
        self.assertEqual(parsed.seeds, [1])
        self.assertEqual(current, parsed.to_dict())
        with self.assertRaises(ValueError):
            migrate({"version": 99})

    def test_schema_contracts(self):
        try:
            from jsonschema import Draft202012Validator
        except ImportError:
            self.skipTest("Install dev extras for JSON Schema validation")
        sha = "a" * 64
        examples = {
            "experiment-v3": dict(
                version=3,
                dataset="mvtec",
                category="grid",
                method="qwen",
                steps=2,
                samples=2,
                render_steps=4,
                batch=2,
                scale=3,
                labels=["bent"],
                snapshot_id=sha,
                code_history=[],
                code=dict(snapshot=dict(id=sha)),
                jpeg_codec=dict(pillow="10", jpeg="6.2"),
            ),
            "export-v1": [
                dict(
                    key="bent_0000",
                    label="bent",
                    category="grid",
                    number=0,
                    seed=2,
                    base_sha=sha,
                    mask_sha=sha,
                    guide_sha=sha,
                    render=dict(file_sha=sha, rgb_sha=sha),
                )
            ],
            "result-v1": dict(
                category="grid",
                method="qwen",
                seed=0,
                selected=dict(accuracy=0.5),
                final=dict(accuracy=0.4),
                epochs=dict(cls=5),
            ),
        }
        for name, v in examples.items():
            schema = read(ROOT / "configs/schemas" / (name + ".json"))
            Draft202012Validator.check_schema(schema)
            validator = Draft202012Validator(schema)
            validator.validate(v)
            self.assertFalse(validator.is_valid({}))
