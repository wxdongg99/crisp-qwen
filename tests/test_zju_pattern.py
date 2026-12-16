"""Check independent schedules, class routing, BF16 exports and safe rolling resumes on CPU."""

from tests import require_qwen

require_qwen()


import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from export_zju_patterns import export
from zju_common import digest, read
from zju_compact import (
    DELTA,
    initial_sha,
    load_delta,
    pack,
    reference,
    retire_previous,
    save_delta,
    unpack,
)
from zju_flow import validate_flow
from zju_pattern import pattern_batches, training_schedule, validation_rows
from zju_protocol import CLASSES, SPLITS, TRAIN
from zju_routes import resolve_routes


def rows(views):
    return [
        dict(key=f"{c}_{i:03}", split=split, view=v)
        for split in ("train", "val")
        for c in CLASSES
        for i in SPLITS[split]
        for v in range(views if split == "train" else 1)
    ]


class ClassTests(unittest.TestCase):
    def test_schedule_is_the_exact_subsequence_including_noise_indices(self):
        data = rows(3)
        total = TRAIN * 3
        mixed, timesteps, indices = training_schedule(data, 3, total, 23)
        self.assertEqual(indices, list(range(total)))
        used = set()
        for label in CLASSES:
            order, times, stream = training_schedule(data, 3, total // len(CLASSES), 23, label)
            self.assertEqual(order, [mixed[i] for i in stream])
            self.assertEqual(times, [timesteps[i] for i in stream])
            self.assertEqual(len(set(order)), len(order))
            self.assertTrue(all(data[i]["key"].startswith(label + "_") for i in order))
            self.assertEqual(set(stream) & used, set())
            used.update(stream)
        self.assertEqual(used, set(indices))

    def test_uneven_end_and_resume(self):
        data = rows(2)
        for label in CLASSES:
            short = training_schedule(data, 2, 7, 23, label)
            long = training_schedule(data, 2, 33, 23, label)
            for a, b in zip(short, long):
                self.assertEqual(len(a), 7)
                self.assertEqual(a, b[:7])
        with self.assertRaises(ValueError):
            training_schedule(data, 2, 8, 23, "other")

    def test_validation_uses_original_draws(self):
        data = rows(2)
        flow = SimpleNamespace(model=torch.nn.Linear(1, 1), compute=lambda x, reference: torch.ones(4))
        calls = []

        def record(i, t, seed):
            calls.append((i, t, seed))

        times = [125, 375, 625, 875]
        validate_flow(flow, record, data, times)
        mixed = list(calls)
        calls.clear()
        for label in CLASSES:
            result = validate_flow(flow, record, data, times, label)
            self.assertEqual(len(result["records"]), 12)
            self.assertTrue(all(r["key"].startswith(label) for r in result["records"]))
        self.assertEqual(mixed, calls)
        bad = rows(2)
        bad[-1]["split"] = "train"
        with self.assertRaises(ValueError):
            validation_rows(bad, CLASSES[-1])

    def test_target_wins_over_normal_source(self):
        inputs = [dict(key=c + "_123", label=c, base_pattern=CLASSES[0]) for c in reversed(CLASSES)]
        batches = list(pattern_batches(inputs, 4, True))
        self.assertEqual([target for target, part in batches], CLASSES)
        for target, part in batches:
            self.assertEqual(part[0]["label"], target)
        self.assertEqual(list(pattern_batches(inputs, 4, False)), [(None, inputs)])
        with self.assertRaises(ValueError):
            list(pattern_batches([dict(inputs[0], label=CLASSES[0])], 4, True))


class DeltaTests(unittest.TestCase):
    def test_all_bf16_bit_patterns_round_trip(self):
        bits = torch.arange(-32768, 32768, dtype=torch.int32).short().view(256, 256)
        value = bits.view(torch.bfloat16)
        base = torch.flip(value, [0, 1])
        blob = pack(value, base)
        self.assertTrue(torch.equal(unpack(blob, base).view(torch.int16), bits))
        with self.assertRaises(ValueError):
            unpack(blob, base[:2])

    def test_independent_delta_loads_and_corrupt_export(self):
        k = "transformer_blocks.30.attn.to_q.weight"
        params = {k: torch.randn(32, 64).bfloat16().float(), "lfp_projection.weight": torch.zeros(32, 1)}
        hashed = initial_sha(params)
        base = reference(params)
        with TemporaryDirectory() as folder:
            path = Path(folder) / DELTA
            expected = {name: p + torch.randn_like(p) * 0.001 for name, p in params.items()}
            save_delta(expected, base, path, hashed)
            sha = digest(path)
            with self.assertRaises(ValueError):
                load_delta(params, base, path, sha, "wrong")
            for _ in range(2):
                params[k].fill_(123)
                load_delta(params, base, path, sha, hashed)
                self.assertTrue(torch.equal(params[k], expected[k].bfloat16().float()))
                self.assertTrue(
                    torch.equal(params["lfp_projection.weight"], expected["lfp_projection.weight"])
                )
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                load_delta(params, base, path, sha, hashed)

    def test_fp32_resume_is_exact_after_rotation(self):
        from train_zju_lfp import restore, snapshot

        key = "transformer_blocks.30.attn.to_k.weight"
        param = torch.nn.Parameter(torch.linspace(0, 1, 16).view(4, 4))
        params = {key: param}
        opt = torch.optim.AdamW([param], lr=5e-6)
        config = dict(
            tune="tail", pattern=CLASSES[0], run_id="xyz", storage="compact", initial=initial_sha(params)
        )
        base = reference(params)
        with TemporaryDirectory() as tmp, ExitStack() as mocks:
            mocks.enter_context(patch("torch.cuda.get_rng_state", return_value=torch.zeros(1)))
            mocks.enter_context(patch("torch.cuda.set_rng_state"))
            mocks.enter_context(patch("torch.cuda.max_memory_allocated", return_value=0))
            root = Path(tmp)
            history = []
            for step in (1, 2):
                param.grad = torch.full_like(param, 0.5)
                opt.step()
                history.append(dict(step=step))
                snapshot(root, None, params, opt, step, config, {"mean": {}}, history, base)
            self.assertFalse((root / "step-00001/resume.pt").exists())
            self.assertTrue((root / "step-00001" / DELTA).exists())
            other = torch.nn.Parameter(torch.zeros_like(param))
            restored = torch.optim.AdamW([other])
            self.assertEqual(restore(root, config, {key: other}, restored), history)
            self.assertTrue(torch.equal(param, other))
            for k in ("exp_avg", "exp_avg_sq", "step"):
                self.assertTrue(torch.equal(restored.state[other][k], opt.state[param][k]))
            other.grad = param.grad.clone()
            opt.step()
            restored.step()
            self.assertTrue(torch.equal(param, other))
            with self.assertRaises(ValueError):
                restore(root, dict(config, pattern=CLASSES[1]), {key: other}, restored)

    def test_rotation_only_after_publication_in_same_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            old, new = root / "step-00001", root / "step-00002"
            for i, path in enumerate((old, new), 1):
                path.mkdir()
                (path / "validation.json").write_text(json.dumps(dict(step=i, run_id="same")))
                (path / DELTA).write_bytes(b"export")
                (path / "resume.pt").write_bytes(b"state")
            (root / "latest").write_text(old.name)
            with self.assertRaises(ValueError):
                retire_previous(root, old, new, "same")
            (root / "latest").write_text(new.name)
            with self.assertRaises(ValueError):
                retire_previous(root, old, new, "other")
            self.assertTrue((old / "resume.pt").exists())
            retire_previous(root, old, new, "same")
            self.assertFalse((old / "resume.pt").exists())
            self.assertTrue((old / DELTA).exists())
            self.assertTrue((new / "resume.pt").exists())

    def test_export_has_no_optimizer_and_rejects_class_swap(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in CLASSES:
                parent = root / label
                d = parent / "step-00010"
                d.mkdir(parents=True)
                (parent / "latest").write_text(d.name)
                config = dict(
                    pattern=label,
                    run_id=label,
                    storage="compact",
                    initial="init",
                    model="q",
                    prompt="test",
                )
                (parent / "config.json").write_text(json.dumps(config))
                (d / DELTA).write_bytes(label.encode())
                (d / "resume.pt").write_bytes(b"large")
                (d / "validation.json").write_text(
                    json.dumps(dict(pattern=label, run_id=label, step=10, adapter_sha=digest(d / DELTA)))
                )
            out = root / "inference"
            export(root, out, 10)
            self.assertEqual(len(list(out.rglob(DELTA))), len(CLASSES))
            self.assertFalse(list(out.rglob("*.pt")))
            cfg = out / CLASSES[0] / "config.json"
            cfg.write_text(json.dumps(dict(read(cfg), pattern=CLASSES[1])))
            with self.assertRaises(ValueError):
                resolve_routes(out)


class PairedCacheTests(unittest.TestCase):
    def test_vae_metadata_only_requires_identical_training_tensors(self):
        from safetensors.torch import save_file
        from compare_zju_patterns import check_cache_pair

        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            data = {"target": torch.ones((1, 4)), "prompt": torch.zeros((1, 3))}
            meta = dict(views_sha="views", model="tiny")
            save_file(data, a, metadata=meta)
            save_file(data, b, metadata=dict(meta, vae="test"))
            self.assertEqual(check_cache_pair(a, b, digest(a), digest(b)), "identical_tensors")
            ref = digest(b)
            save_file(dict(data, target=torch.zeros(1, 4)), b, metadata=meta)
            with self.assertRaisesRegex(ValueError, "changed"):
                check_cache_pair(a, b, digest(a), ref)
            with self.assertRaisesRegex(ValueError, "Different cached tensor"):
                check_cache_pair(a, b, digest(a), digest(b))
            save_file(data, b, metadata=dict(meta, model="other"))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                check_cache_pair(a, b, digest(a), digest(b))
