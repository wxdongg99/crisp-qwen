"""Crash boundaries, resource admission and incomplete batch reporting."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


from crisp_qwen.workflow.executors.local import Runner
from crisp_qwen.core.job import Job
from crisp_qwen.evaluation.common.checkpoint import Checkpoints, Winner
from crisp_qwen.core.io import read
import crisp_qwen.workflow.batch as experiment_batch


class ReliableRuns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "workflow").mkdir()

    def test_reservations_and_release_on_low_memory(self):
        runner = Runner(self.root, ["0"], ["render"], False)
        q = runner.admission
        q.dir = self.root / "locks"
        job = Job("render", "x", (), ())
        with patch("crisp_qwen.workflow.gpu.available", return_value={"0": 24000}):
            first = q.reserve("0", "train")
            self.assertIsNone(q.reserve("0", "loc"))
            first[0].unlink()
            q.learn(dict(kind="render", peak_mib=23500))
            with patch(
                "crisp_qwen.workflow.executors.local.subprocess.Popen"
            ) as launch, self.assertRaisesRegex(RuntimeError, "Free MiB"):
                runner.group("render", [job])
            launch.assert_not_called()

    def test_gpu_wait_rechecks(self):
        import sys

        src = self.root / "child.py"
        dest = self.root / "ok"
        src.write_text(
            "import os,sys; from pathlib import Path;Path(sys.argv[1]).write_text(os.environ['CUDA_DEVICE_ORDER'])"
        )
        runner = Runner(self.root, ["0"], ["train"], False, wait=0.1)
        runner.admission.dir = self.root / "locks"
        with patch.dict("os.environ", QWEN_PYTHON=sys.executable), patch(
            "crisp_qwen.workflow.gpu.available", side_effect=[{"0": 4}, {"0": 25000}]
        ):
            runner.group("train", [Job("train", str(src), (dest,), (dest,))])
        self.assertEqual(dest.read_text(), "PCI_BUS_ID")
        self.assertFalse(list(runner.admission.dir.glob("*.mib")))

    def test_partial_never_claims_a_complete_benchmark(self):
        task = self.root / "worker.json"
        data = dict(
            categories=["a", "b"],
            assignments=[["a", "b"]],
            runs=dict(a="a"),
            index=0,
            failures={"b": "error"},
            protocol=dict(dataset="mvtec", method="q", seeds=[1], paired=False),
            rows=[
                dict(
                    category="a",
                    method="q",
                    seed=1,
                    epochs=dict(cls=1),
                    selected=dict(accuracy=0.5),
                    final=dict(accuracy=0.4),
                )
            ],
        )
        experiment_batch.write_bundle(task, data)
        with self.assertRaises(ValueError):
            experiment_batch.collect(self.root, [task])
        experiment_batch.collect(self.root, [task], allow_partial=True)
        self.assertEqual(read(self.root / "partial-summary.json")["missing"], ["b"])
        self.assertFalse((self.root / "summary.json").exists())

    def test_crash_after_each_epoch_stale_exports_and_perturbed_replay(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch environment only")
        for cut in range(1, 9):
            model = torch.nn.Linear(1, 1, bias=False)
            best = Winner()
            ck = Checkpoints(self.root / "last.pt", 3)
            rows = []

            def step(n, delta):
                model.weight.data.fill_(n + delta)
                item = dict(epoch=n, selection=(n % 4) + delta)
                rows.append(item)
                best.observe(model, item, model.weight)

            for epoch in range(1, cut + 1):
                step(epoch, 0)
                if epoch == 1 or ck.due(epoch, 8):
                    ck.save(dict(net=model.state_dict(), history=rows, **best.state()))
            model.weight.data.fill_(999)
            torch.save(model.state_dict(), self.root / "best.pt")
            np.save(self.root / "selected.npy", [999])
            saved = torch.load(ck.path, weights_only=True)
            rows = saved["history"]
            best = Winner()
            best.restore(saved)
            for epoch in range(len(rows) + 1, 9):
                step(epoch, -0.25)
            best.publish(self.root)
            selected = max(rows, key=lambda x: x["selection"])
            expected = selected["epoch"] + (selected["selection"] - selected["epoch"] % 4)
            self.assertEqual(np.load(self.root / "selected.npy").item(), expected)
            self.assertEqual(
                torch.load(self.root / "best.pt", weights_only=True)["weight"].item(), expected
            )
