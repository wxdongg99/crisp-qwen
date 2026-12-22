"""Exercise the default run planner without loading a model or starting a GPU job."""

from tests import require_qwen

require_qwen()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from crisp_qwen.generation.qwen.train import parse_args, run, training_jobs
from crisp_qwen.generation.adapters.registry import LoRA
from crisp_qwen.generation.qwen.views import FLOW
from crisp_qwen.data.zju.cohort_ids import CLASSES


class PatternDefaults(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def args(self, *opts):
        return parse_args(["--root", str(self.root), *opts])

    def saved(self, label, *, tune="lora", steps=123):
        out = self.root / label
        out.mkdir()
        (out / "config.json").write_text(json.dumps(dict(pattern=label, tune=tune, steps=steps)))
        (out / "latest").write_text(f"step-{steps:05}")

    def test_default_runs_four_separate_loras(self):
        with patch("crisp_qwen.generation.qwen.train.train") as mock:
            run(self.args())
        self.assertEqual([c.args[0].pattern for c in mock.call_args_list], CLASSES)
        self.assertEqual(len({id(c.args[2]) for c in mock.call_args_list}), len(CLASSES))
        for args, out, adapter in (c.args for c in mock.call_args_list):
            self.assertIsInstance(adapter, LoRA)
            self.assertEqual(out, self.root / args.pattern)
            self.assertEqual(args.steps * len(CLASSES), FLOW["steps"])
            self.assertEqual((args.objective, args.optimizer, args.lr), ("global", "adamw", 1e-4))

    def test_single_and_explicit_ablations(self):
        def one(*opts):
            (job,) = training_jobs(self.args(*opts))
            return job

        pattern = one("--pattern", CLASSES[0])
        self.assertEqual((pattern.name, pattern.tune), (CLASSES[0], "lora"))
        shared = one("--name", "global")
        self.assertIsNone(shared.pattern)
        self.assertEqual(shared.steps, FLOW["steps"])
        tail = one("--pattern", CLASSES[-1], "--tune", "tail", "--steps", "99")
        self.assertEqual((tail.tune, tail.steps), ("tail", 99))
        with self.assertRaises(ValueError):
            one("--name", CLASSES[0])

    def test_resume_existing_and_start_unseen_classes_with_same_budget(self):
        with self.assertRaisesRegex(ValueError, "No committed"):
            training_jobs(self.args("--resume"))
        self.saved(CLASSES[0])
        jobs = training_jobs(self.args("--resume"))
        self.assertEqual([j.pattern for j in jobs if j.resume], CLASSES[:1])
        self.assertEqual({j.steps for j in jobs}, {123})
        self.saved(CLASSES[1], tune="tail")
        with self.assertRaisesRegex(ValueError, "conflicts"):
            training_jobs(self.args("--resume"))

    def test_preserve_legacy_tail_and_preflight_every_output(self):
        self.saved(CLASSES[-1], tune="tail")
        (job,) = training_jobs(self.args("--resume", "--pattern", CLASSES[-1]))
        self.assertEqual(job.tune, "tail")
        with self.assertRaises(FileExistsError):
            run(self.args())
        self.assertFalse((self.root / CLASSES[0]).exists())
        with self.assertRaisesRegex(ValueError, "conflicts"):
            training_jobs(self.args("--resume", "--tune", "lora"))

    def test_resume_keeps_paired_probability_including_zero(self):
        self.saved(CLASSES[0])
        file = self.root / CLASSES[0] / "config.json"
        file.write_text(
            json.dumps(
                dict(json.loads(file.read_text()), augmentation="crisp-v2", augment_probability=0.0)
            )
        )
        self.assertEqual({j.augment_probability for j in training_jobs(self.args("--resume"))}, {0.0})
        with self.assertRaisesRegex(ValueError, "probability"):
            training_jobs(self.args("--resume", "--augment-probability", "0.8"))

    def test_one_capture_stream_but_independent_adapters(self):
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.Stream"
        ) as stream, patch("torch.cuda.reset_peak_memory_stats"), patch(
            "crisp_qwen.generation.qwen.train.log_device_memory"
        ) as boundary, patch("crisp_qwen.generation.qwen.train.train") as train:
            run(self.args())
        stream.assert_called_once_with()
        self.assertEqual(len(train.call_args_list), len(CLASSES))
        for call in train.call_args_list:
            self.assertIs(call.kwargs["capture_stream"], stream.return_value)
        self.assertEqual(
            [(c.args[0].name, c.args[1]) for c in boundary.call_args_list],
            [(name, phase) for name in CLASSES for phase in ("before", "after")],
        )

    def test_recover_one_uncommitted_class_and_keep_completed_siblings(self):
        self.saved(CLASSES[0])
        self.saved(CLASSES[1])
        path = self.root / CLASSES[1]
        (path / "latest").unlink()
        for f in (".train.lock", "run.json", "base.json"):
            (path / f).write_text("{}" if f.endswith(".json") else "")
        jobs = training_jobs(self.args("--resume"))
        self.assertEqual([j.restart for j in jobs], [False, True, False, False])
        self.assertEqual([j.resume for j in jobs], [True, True, False, False])
        self.assertEqual({j.steps for j in jobs}, {123})
        before = {p: p.read_bytes() for p in path.iterdir()}
        with self.assertRaisesRegex(ValueError, "conflicts"):
            training_jobs(self.args("--resume", "--steps", "125"))
        self.assertEqual(before, {p: p.read_bytes() for p in path.iterdir()})
        with self.assertRaises(FileExistsError):
            run(self.args())

    def test_pre_config_crash_needs_no_directory_deletion(self):
        folder = self.root / CLASSES[0]
        folder.mkdir()
        for lock in (False, True):
            if lock:
                (folder / ".train.lock").touch()
            job = training_jobs(self.args("--resume"))[0]
            self.assertTrue(job.restart)
            self.assertFalse(job.resume)
        (folder / "run.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "configuration"):
            training_jobs(self.args("--resume"))

    def test_never_reinitialize_an_orphan_checkpoint_or_unknown_files(self):
        self.saved(CLASSES[-1])
        path = self.root / CLASSES[-1]
        (path / "latest").unlink()
        for name in ("step-00120", "result.json", "state.pt", "note.txt", "run.json"):
            with self.subTest(name=name):
                item = path / name
                if name.startswith("step-"):
                    item.mkdir()
                elif name == "run.json":
                    item.symlink_to(path / "config.json")
                else:
                    item.write_text("keep")
                with self.assertRaisesRegex(ValueError, "Unexpected file"):
                    run(self.args("--resume"))
                self.assertFalse((self.root / CLASSES[0]).exists())
                self.assertTrue(item.exists())
                item.rmdir() if item.is_dir() else item.unlink()

    def test_recheck_directory_under_lock(self):
        from crisp_qwen.generation.qwen.train import run_one

        self.saved(CLASSES[0])
        path = self.root / CLASSES[0]
        (path / "latest").unlink()
        job = training_jobs(self.args("--resume"))[0]
        (path / "latest").write_text("step-00120")
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            run_one(job)
        self.assertEqual((path / "latest").read_text(), "step-00120")
