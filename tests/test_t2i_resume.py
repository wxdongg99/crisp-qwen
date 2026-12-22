"""Sampler cursor and recovery contracts for the pinned single-device DreamBooth script."""

import ast
import importlib.util
import random
import tempfile
import unittest
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from research.t2i.train_t2i_mask import TRAINER


def upstream():
    # Exercise the exact pinned class on CPU without importing a full Diffusers runtime.
    node = next(
        n
        for n in ast.parse(TRAINER.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "BucketBatchSampler"
    )
    scope = dict(BatchSampler=object, DreamBoothDataset=object, random=random)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(TRAINER), "exec"), scope)
    return scope[node.name]


def data(n=60):
    return SimpleNamespace(
        buckets=[0, 1], pixel_values=[(None, 0 if i < n // 2 else 1) for i in range(n)]
    )


def endless(sampler):
    while True:
        yield from sampler


class Sampler(unittest.TestCase):
    def test_mid_epoch_last_prefetch_boundary_and_second_restart(self):
        from research.t2i.t2i_resume import Shuffle, SAMPLER

        base = upstream()
        target = base(data(), 4, True, 23)
        n = len(target)
        expected = list(islice(endless(target), n * 14))
        for stop in [1, n - 1, n, n + 1, n * 10 + 3]:
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as d:
                path = Path(d)
                cursor = Shuffle("grid/glue")
                bucket = cursor.wrap(base)
                live = bucket(data(), 4, True, 23)
                cache = bucket(data(), 4, False, 23)
                list(cache)
                seq = endless(live)
                self.assertEqual(list(islice(seq, stop)), expected[:stop])
                if stop % n:
                    next(seq)  # Accelerate prefetches one batch.
                cursor.save(path, stop)
                self.assertLessEqual((path / SAMPLER).stat().st_size, 4096)
                resume = Shuffle("grid/glue")
                sampler = resume.wrap(base)(data(), 4, True, 23)
                restored = []
                resume.restore(path, stop, lambda: restored.append(1))
                start = endless(sampler)
                self.assertEqual(list(islice(start, n + 1)), expected[stop : stop + n + 1])
                self.assertEqual(len(restored), int(stop % n != 0))
                second = path / "next"
                second.mkdir()
                resume.save(second, stop + n + 1)
                final = Shuffle("grid/glue")
                sampler = final.wrap(base)(data(), 4, True, 23)
                final.restore(second, stop + n + 1, lambda: None)
                self.assertEqual(
                    list(islice(endless(sampler), n)), expected[stop + n + 1 : stop + 2 * n + 1]
                )

    def test_invalid_cursor_or_wrong_run_fails_before_shuffling(self):
        from research.t2i.t2i_resume import Shuffle, SAMPLER

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            cursor = Shuffle("grid")
            base = upstream()
            list(islice(cursor.wrap(base)(data(), 4, True, 23), 2))
            cursor.save(path, 2)
            for name, seed, size, count, step in [
                ("wrong", 23, 4, 60, 2),
                ("grid", 25, 4, 60, 2),
                ("grid", 23, 2, 60, 2),
                ("grid", 23, 4, 61, 2),
                ("grid", 23, 4, 60, 3),
            ]:
                other = Shuffle(name)
                other.wrap(base)(data(count), size, True, seed)
                with self.assertRaises(ValueError):
                    other.restore(path, step, lambda: None)
            src = path / SAMPLER
            raw = src.read_bytes()
            for bad in (b"", raw[:80], raw[:-1] + bytes([raw[-1] ^ 1])):
                src.write_bytes(bad)
                with self.assertRaises(ValueError):
                    cursor.restore(path, 2, lambda: None)

    def test_seek_does_not_visit_previous_epochs(self):
        from research.t2i.t2i_resume import Shuffle

        base = upstream()
        calls = []

        class Count(base):
            def __iter__(self):
                calls.append(1)
                yield from super().__iter__()

        with tempfile.TemporaryDirectory() as d:
            cursor = Shuffle("k")
            item = cursor.wrap(Count)(data(), 4, True, 23)
            stream = endless(item)
            stop = 1000 * len(item) + 2
            list(islice(stream, stop))
            cursor.save(Path(d), stop)
            expected = next(stream)
            resumed = Shuffle("k")
            sampler = resumed.wrap(Count)(data(), 4, True, 23)
            resumed.restore(Path(d), stop, lambda: None)
            calls.clear()
            self.assertEqual(next(iter(sampler)), expected)
            self.assertEqual(calls, [1])


class Checkpoints(unittest.TestCase):
    def test_checkpoints_bound_to_files_and_only_the_latest_is_opened(self):
        from research.t2i.t2i_resume import Shuffle, latest, seal, verify_state, SAMPLER

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cursor = Shuffle("run")
            seq = endless(cursor.wrap(upstream())(data(), 4, True, 23))
            for step in range(1, 13):
                next(seq)
                if step in (2, 12):
                    folder = root / f"checkpoint-{step}"
                    folder.mkdir()
                    for name in (
                        "scheduler.bin",
                        "optimizer.bin",
                        "random_states_0.pkl",
                        "pytorch_lora_weights.safetensors",
                    ):
                        (folder / name).write_bytes(b"ab")
                    seal(cursor, folder, step, {}, "test")
            (root / ".checkpoint-18-staging").mkdir()
            (root / "checkpoint-2" / SAMPLER).unlink()
            self.assertEqual(latest(root), 12)
            verify_state(folder, 12, "run")
            self.assertLess((folder / SAMPLER).stat().st_size, 4096)
            with self.assertRaises(ValueError):
                verify_state(folder, 12, "wrong")
            (folder / "optimizer.bin").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                verify_state(folder, 12, "run")

    def test_csv_resume_rolls_back_only_uncommitted_rows(self):
        from research.t2i.t2i_resume import prefixes, history

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            file = root / "alignment.csv"
            file.write_bytes(b"group,step,rank,correlation\r\ngrid,0,3.0,\r\ngrid,4,2.1,0.9\r\n")
            signature = prefixes(root, ["alignment.csv"])
            with file.open("ab") as f:
                f.write(b"grid,8,2,1\r\n")
            rows = history(root, signature, "alignment.csv")
            self.assertEqual([r["step"] for r in rows], [0, 4])
            self.assertIsNone(rows[0]["correlation"])
            self.assertEqual(rows[1]["rank"], 2.1)
            file.write_text("damaged")
            with self.assertRaises(ValueError):
                history(root, signature, "alignment.csv")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch")
    def test_real_dataloader_restore_mid_epoch_and_on_boundary(self):
        import torch
        from research.t2i.t2i_resume import Shuffle

        cls = upstream()
        for cut in (3, 13, 14, 15, 27):
            with self.subTest(step=cut), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(23)

                def setup():
                    c = Shuffle("same")
                    batch = c.wrap(cls)(data(), 4, True, 23)
                    return c, endless(torch.utils.data.DataLoader(list(range(60)), batch_sampler=batch))

                def take(stream, n):
                    return [(next(stream).tolist(), torch.rand(4).tolist()) for _ in range(n)]

                cur, stream = setup()
                take(stream, cut)
                cur.save(Path(folder), cut)
                rng = torch.get_rng_state()
                expected = take(stream, 20)
                cursor, restored = setup()
                torch.set_rng_state(rng)
                cursor.restore(Path(folder), cut, lambda: torch.set_rng_state(rng))
                self.assertEqual(take(restored, 20), expected)


class Monitor(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch")
    def test_checkpoint_publishes_after_its_log_and_cannot_silently_lose_rng(self):
        import torch
        from research.t2i.t2i_monitor import monitored_accelerator
        from research.t2i.t2i_resume import Shuffle, verify_state

        class Base:
            num_processes = 1

            def init_trackers(self):
                pass

            def log(self, *a, **kw):
                pass

            def save_state(self, folder):
                for name in (
                    "scheduler.bin",
                    "optimizer.bin",
                    "random_states_0.pkl",
                    "pytorch_lora_weights.safetensors",
                ):
                    (Path(folder) / name).write_bytes(b"checkpoint")

            def load_state(self, folder):
                torch.rand(1)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cursor = Shuffle("job")
            base = upstream()
            next(iter(cursor.wrap(base)(data(), 4, True, 23)))
            acc = monitored_accelerator(Base, [], {}, {}, root, cursor=cursor)()
            acc.init_trackers()
            file = root / "checkpoint-1"
            acc.save_state(str(file))
            self.assertFalse(file.exists())
            acc.log({"loss": 1.0}, step=1)
            info = verify_state(file, 1, "job")
            self.assertEqual(info["logs"], {})
            restart = Shuffle("job")
            restart.wrap(base)(data(), 4, True, 23)
            b = monitored_accelerator(Base, [], {}, {}, root, cursor=restart, resume=info)()
            b.init_trackers()
            with self.assertRaisesRegex(ValueError, "RNG"):
                b.load_state(str(file))


class Entry(unittest.TestCase):
    def test_plain_and_monitored_runs_use_the_same_checkpoint_adapter(self):
        from research.t2i.train_t2i_mask import worker_command

        for interval in (0, 3):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                path = root / "job.json"
                tag = dict(
                    manifest="m",
                    arm="repeat",
                    alignment_steps=interval,
                    checkpoint_steps=2,
                    seed=23,
                    validation=None,
                    steps_by_group={"shared": 6},
                    options=dict(panel=str(root)),
                )
                args = worker_command(
                    path, tag, dict(dataset=dict(size=256), groups=["a/b"]), None, root, root, root, 4
                )
                self.assertEqual(Path(args[2]).name, "t2i_monitor.py")
                self.assertEqual(args[-2:], ["--resume_from_checkpoint", "checkpoint-4"])
                self.assertTrue(path.is_file())

    def test_skip_complete_only_when_the_adapter_matches(self):
        from research.t2i.train_t2i_mask import finished, WEIGHTS
        from crisp_qwen.core.hashing import digest

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(finished(root, {}, "g"))
            (root / WEIGHTS).write_bytes(b"complete")
            registry = {"g": digest(root / WEIGHTS)}
            self.assertTrue(finished(root, registry, "g"))
            (root / WEIGHTS).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                finished(root, registry, "g")


class StableLogs(unittest.TestCase):
    def test_restore_and_append_preserves_older_checkpoint_csv_prefix(self):
        from research.t2i.t2i_resume import prefixes, history
        from crisp_qwen.core.io import write_csv

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            rows = [
                dict(group="grid/glue", step=0, correlation=None, fg_tokens=16, rank=11.5, joint_signal=0)
            ]
            name = "alignment.csv"
            write_csv(folder / name, rows)
            checks = prefixes(folder, [name])
            prev = history(folder, checks, name)
            write_csv(folder / name, prev + [dict(rows[0], step=3)])
            self.assertEqual(history(folder, checks, name), rows)


class LegacyBridge(unittest.TestCase):
    def test_next_checkpoint_after_historical_resume_is_seekable(self):
        from research.t2i.t2i_resume import Shuffle

        base = upstream()
        for n in (60, 84):
            d = SimpleNamespace(buckets=[0], pixel_values=[(None, 0)] * n)
            expected = list(islice(endless(base(d, 4, True, 23)), 625))
            cursor = Shuffle("dense")
            bucket = cursor.wrap(base)(d, 4, True, 23)
            reset = []
            cursor.legacy(600, lambda: reset.append(True))
            self.assertEqual(list(islice(endless(bucket), 4)), expected[600:604])
            self.assertEqual(bool(reset), bool(600 % len(bucket)))
            with tempfile.TemporaryDirectory() as td:
                cursor.save(Path(td), 604)
                resumed = Shuffle("dense")
                sampler = resumed.wrap(base)(d, 4, True, 23)
                resumed.restore(Path(td), 604, lambda: None)
                self.assertEqual(list(islice(endless(sampler), 21)), expected[604:625])


class LauncherSafety(unittest.TestCase):
    def test_final_checkpoint_after_crash_can_be_exported_without_extra_update(self):
        from research.t2i.train_t2i_mask import launch, WEIGHTS
        from research.t2i.t2i_resume import Shuffle, seal
        from crisp_qwen.core.io import read
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            panel = root / "panel"
            panel.mkdir()
            (panel / "manifest.json").write_text("{}")
            model = root / "model"
            model.mkdir()
            for name in ("transformer", "processor", "text_encoder", "scheduler", "vae"):
                (model / name).mkdir()
            (model / "model_index.json").write_text("{}")
            tag = SimpleNamespace(
                panel=panel,
                model=str(model),
                vae="original",
                arm="repeat",
                seed=23,
                steps=3,
                checkpoint_steps=3,
                export_steps=[3],
                alignment_steps=0,
                validation_steps=0,
                independent=False,
                out=root / "saved",
                resume=False,
            )
            fake = SimpleNamespace(path=model / "vae", identity={"kind": "original"})
            meta = dict(groups={"test/a": {}}, dataset={"name": "test", "size": 256}, per_class=4)

            def stop(cmd, **kwargs):
                state = Shuffle(read(cmd[3])["identity"])
                list(islice(state.wrap(upstream())(data(), 4, True, 23), 3))
                folder = tag.out / "checkpoint-3"
                folder.mkdir()
                for f in (WEIGHTS, "optimizer.bin", "scheduler.bin", "random_states_0.pkl"):
                    (folder / f).write_bytes(b"original")
                seal(state, folder, 3, {}, "rng")
                raise InterruptedError

            with patch("research.t2i.train_t2i_mask.resolve_vae", return_value=fake), patch(
                "research.t2i.train_t2i_mask.verify", return_value=(meta, {"test/a": []})
            ), patch("research.t2i.train_t2i_mask.subprocess.run", side_effect=stop) as run:
                with self.assertRaises(InterruptedError):
                    launch(tag)
                tag.resume = True
                launch(tag)
                launch(tag)
                self.assertEqual(run.call_count, 1)
                self.assertTrue((tag.out / WEIGHTS).samefile(tag.out / "snapshots/3" / WEIGHTS))
                tag.seed = 44
                with self.assertRaisesRegex(ValueError, "Different T2I configuration"):
                    launch(tag)
