"""The collector must not hide the producing snapshot or pool unlike evaluations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from crisp_qwen.core.io import read
from crisp_qwen.workflow.batch import collect, write_bundle
from crisp_qwen.workflow.comparability import fixed_code
from crisp_qwen.workflow.integrity import differing, output_map


class BatchContracts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def bundle(self, index, *, change=None, epochs=30):
        names = ["grid", "leather"]
        name = names[index]
        key = str(index + 1) * 64
        files = {
            "src/crisp_qwen/generation/qwen/render.py": key,
            "src/crisp_qwen/evaluation/native/engine.py": "native",
            "scripts/crisp_evaluation.py": "entry",
            "src/crisp_qwen/data/export.py": "data",
            "crisp/unet_utils/model.py": "crisp",
        }
        if change:
            files[change] = "different"
        info = dict(
            stages={stage: [key] for stage in ("render", "eval", "report")}, fixed=[fixed_code(files)]
        )
        protocol = dict(
            dataset="mvtec",
            seeds=[7],
            method="q",
            paired=False,
            epochs=epochs,
            code={"snapshot": {"id": key}},
        )
        payload = dict(
            categories=names,
            assignments=[[v] for v in names],
            runs={name: key},
            index=index,
            protocol=protocol,
            versions={name: info},
            rows=[
                dict(
                    category=name,
                    method="q",
                    seed=7,
                    epochs=dict(cls=1),
                    selected=dict(accuracy=0.8),
                    final=dict(accuracy=0.5),
                )
            ],
        )
        f = self.root / f"worker-{index}.json"
        write_bundle(f, payload)
        return f

    def test_mixed_is_explicit_and_history_is_visible(self):
        files = [self.bundle(0), self.bundle(1)]
        with self.assertRaisesRegex(ValueError, "snapshots"):
            collect(self.root, files)
        self.assertFalse((self.root / "SUMMARY.md").exists())
        collect(self.root, files, allow_mixed=True)
        summary = read(self.root / "summary.json")
        text = (self.root / "SUMMARY.md").read_text()
        self.assertIn("跨版本汇总", text)
        for name, meta in summary["versions"].items():
            self.assertIn(name, text)
            self.assertIn(meta["stages"]["render"][0], text)
        self.assertEqual(set(summary["versions"]), {"grid", "leather"})

    def test_opt_in_cannot_relax_shared_dependencies_or_metric_rules(self):
        for key in (
            "src/crisp_qwen/evaluation/native/engine.py",
            "scripts/crisp_evaluation.py",
            "src/crisp_qwen/core/metrics.py",
            "src/crisp_qwen/data/export.py",
            "crisp/unet_utils/model.py",
            "configs/datasets/mvtec.json",
            "unclassified",
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Non-generation"):
                collect(self.root, [self.bundle(0), self.bundle(1, change=key)], allow_mixed=True)
        with self.assertRaisesRegex(ValueError, "protocol"):
            collect(self.root, [self.bundle(0), self.bundle(1, epochs=31)], allow_mixed=True)

    def test_collection_receipt_binds_workers_and_all_summary_outputs(self):
        files = [self.bundle(0), self.bundle(1)]
        collect(self.root, files, allow_mixed=True)
        target = self.root / "batch-receipt.json"
        self.assertTrue(target.is_file())
        receipt = read(target)["payload"]
        self.assertTrue(receipt["complete"])
        self.assertEqual(set(receipt["runs"]), {"grid", "leather"})
        self.assertEqual(len(receipt["workers"]), 2)
        stamps = {p: p.stat().st_mtime_ns for p in self.root.iterdir()}
        collect(self.root, files[::-1], allow_mixed=True)
        self.assertEqual(stamps, {p: p.stat().st_mtime_ns for p in self.root.iterdir()})
        for name in ("SUMMARY.md", "summary.json", "summary-seeds.csv"):
            path = self.root / name
            before = path.read_bytes()
            path.write_bytes(before + b" ")
            with self.assertRaisesRegex(ValueError, name):
                collect(self.root, files, allow_mixed=True)
            self.assertEqual(path.read_bytes(), before + b" ")
            path.write_bytes(before)
        payload = read(files[1])["payload"]
        payload["rows"][0]["selected"]["accuracy"] = 0.2
        write_bundle(files[1], payload)
        with self.assertRaisesRegex(ValueError, "worker"):
            collect(self.root, files, allow_mixed=True)

    def test_partial_is_not_a_completion_marker(self):
        first = self.bundle(0)
        collect(self.root, [first], allow_partial=True)
        self.assertFalse((self.root / "batch-receipt.json").exists())
        receipt = self.root / "partial-batch-receipt.json"
        self.assertTrue(receipt.is_file())
        self.assertFalse(read(receipt)["payload"]["complete"])
        self.assertEqual(read(receipt)["payload"]["missing"], ["leather"])
        collect(self.root, [first, self.bundle(1)], allow_mixed=True)
        self.assertTrue(read(self.root / "batch-receipt.json")["payload"]["complete"])

    def test_receipt_corruption_cannot_be_published_over(self):
        files = [self.bundle(0), self.bundle(1)]
        collect(self.root, files, allow_mixed=True)
        path = self.root / "batch-receipt.json"
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "batch-receipt"):
            collect(self.root, files, allow_mixed=True)
        self.assertEqual(path.read_text(), "{}")

    def test_migrating_old_summary_never_overwrites_existing_files(self):
        files = [self.bundle(0), self.bundle(1)]
        collect(self.root, files, allow_mixed=True)
        marker = self.root / "batch-receipt.json"
        reports = [self.root / k for k in ("summary.json", "SUMMARY.md", "summary-seeds.csv")]
        old = [p.stat().st_mtime_ns for p in reports]
        marker.unlink()
        collect(self.root, files, allow_mixed=True)
        self.assertTrue(marker.exists())
        self.assertEqual(old, [p.stat().st_mtime_ns for p in reports])
        marker.unlink()
        reports[1].write_text("changed")
        with self.assertRaisesRegex(ValueError, "SUMMARY.md"):
            collect(self.root, files, allow_mixed=True)
        self.assertFalse(marker.exists())
        self.assertEqual(reports[1].read_text(), "changed")

    def test_old_and_portable_receipt_paths(self):
        self.assertEqual(differing({"x": None}, {}), ["x"])
        self.assertEqual(output_map(self.root, {"files": {str(self.root / "a"): "v"}}), {"a": "v"})
        for p in ("../outside", "/unrelated"):
            with self.assertRaises(ValueError):
                output_map(self.root, {"file_base": "run", "files": {p: "v"}})
        with self.assertRaisesRegex(ValueError, "moved"):
            output_map(self.root, {"files": {"/other/a": "v"}})
