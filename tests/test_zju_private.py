"""A routed update must be the sum of two LoRAs with independent optimizer clocks."""

from tests import require_qwen

require_qwen()

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from torch.nn import functional as F
from diffusers import QwenImage21Pipeline
from safetensors.torch import load_file

from tests.test_zju_adapters import tiny
from crisp_qwen.generation.adapters.registry import LoRA, restore_weights
from crisp_qwen.generation.adapters.routed import SharedPrivateLoRA
from crisp_qwen.core.io import atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.flow import configure_lora
from crisp_qwen.generation.adapters.private import PrivateAdapters, check_steps, group
from crisp_qwen.data.zju.cohort_ids import CLASSES


class SharedPrivateTests(unittest.TestCase):
    def setUp(self):
        self.net, self.shared = configure_lora(tiny())
        self.branches = PrivateAdapters(self.net, self.shared, 2)
        self.params = {**self.shared, **self.branches.parameters()}

    def test_rank_override_and_resume(self):
        from crisp_qwen.generation.qwen.train import parse_args, training_jobs

        with tempfile.TemporaryDirectory() as d:

            def job(*extra):
                return training_jobs(parse_args(["--root", d, "--name", "mix", *extra]))[0]

            with self.assertRaisesRegex(ValueError, "private-rank"):
                job("--private-rank", "2")
            a = job("--tune", "lora_routed", "--private-rank", "3")
            self.assertEqual(SharedPrivateLoRA(a).private_rank, 3)
            folder = Path(d) / "mix"
            folder.mkdir()
            atomic_json(folder / "config.json", dict(steps=a.steps, tune=a.tune, private_rank=3))
            (folder / "latest").write_text("step-00120")
            self.assertEqual(SharedPrivateLoRA(job("--resume")).private_rank, 3)
            with self.assertRaisesRegex(ValueError, "rank changed"):
                job("--resume", "--private-rank", "1")

    def test_zero_start_isolated_storage_and_refresh(self):
        families = list(self.branches.banks.values())
        for peers in zip(*(list(bank.values()) for bank in families)):
            self.assertEqual(len({p.data_ptr() for p in peers}), len(CLASSES))
            for p in peers[1:]:
                torch.testing.assert_close(p, peers[0])
        q = self.net.transformer_blocks[0].attn.to_q
        x = torch.randn(4, q.in_features)
        self.branches.select(CLASSES[0])
        torch.testing.assert_close(q(x), q.base_layer(x), atol=0, rtol=0)
        with torch.no_grad():
            for v in families[0].values():
                v.fill_(0.125)
        self.branches.select(CLASSES[0])
        self.assertFalse(torch.equal(q(x), q.base_layer(x)))
        self.branches.select(CLASSES[1])
        torch.testing.assert_close(q(x), q.base_layer(x), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            self.branches.select("unknown")

    def test_only_shared_and_selected_leaf_update(self):
        opt = torch.optim.AdamW(self.params.values(), lr=0.01, weight_decay=0.1)
        history = []
        for idx in (0, 0, 3, 1, 2):
            label = CLASSES[idx]
            self.branches.select(label)
            self.net.zero_grad(set_to_none=True)
            old = {k: p.detach().clone() for k, p in self.params.items()}
            for p in self.net.parameters():
                if p.requires_grad:
                    p.grad = torch.ones_like(p)
            self.branches.collect()
            with self.assertRaisesRegex(ValueError, "Stale"):
                self.branches.collect()
            opt.step()
            for k, v in self.params.items():
                active = group(k) in ("default", label)
                self.assertEqual(v.grad is not None, active)
                self.assertEqual(not torch.equal(v, old[k]), active)
            history.append({"key": label + "_002"})
            state = dict(optimizer=opt.state_dict(), trainable=self.params, step=len(history))
            check_steps(state, history)
        state["optimizer"]["state"][len(self.shared)]["step"].add_(1)
        with self.assertRaisesRegex(ValueError, "clock"):
            check_steps(state, history)

    def test_select_row_uses_target_for_train_and_validation(self):
        a = object.__new__(SharedPrivateLoRA)
        a.private = self.branches
        data = SimpleNamespace()
        views = dict(
            rows=[dict(key="pattern19_001", split="train"), dict(key="pattern18_007", split="val")]
        )
        a.bind_inputs(data, views, self.params, {})
        data.select_row(0)
        self.assertEqual(a.private.current, "pattern19")
        data.select_row(1)
        self.assertEqual(a.private.current, "pattern18")

    def test_round_trip_and_inference_sum(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "step-00012"
            cfg = dict(
                tune="lora_routed",
                lr=1e-4,
                private_labels=CLASSES,
                rank=8,
                alpha=8,
                private_rank=2,
                private_alpha=2,
                trainable_tensors=len(self.params),
            )
            with torch.no_grad():
                for k, v in self.params.items():
                    v.fill_(0.125 if group(k) == "default" else (1 + CLASSES.index(group(k))) / 32)
            adapter = SharedPrivateLoRA
            exported = folder / adapter.filename
            state = dict(config=cfg, trainable=adapter.save(self.net, self.params, exported, None, cfg))
            receipt = dict(step=12, adapter_sha=digest(exported), **adapter.extra_receipt(folder))
            atomic_json(folder / "validation.json", receipt)
            _, routes, info = adapter.checkpoint(folder, cfg)
            self.assertEqual(info["weight_sha"], digest(exported))
            with self.assertRaisesRegex(ValueError, "private branches"):
                LoRA.checkpoint(folder, {})
            target = {k: torch.nn.Parameter(torch.zeros_like(p)) for k, p in self.params.items()}
            restore_weights(folder, state, target, receipt)
            self.assertTrue(all(torch.equal(target[k], p) for k, p in self.params.items()))
            pipe = QwenImage21Pipeline(None, None, None, MagicMock(), tiny())
            spec = SimpleNamespace(weights=folder, routes=routes)
            switch = adapter.load_for_inference(pipe, spec)
            self.assertEqual(len(load_file(exported)), len(self.shared))
            for name in [*CLASSES, CLASSES[0]]:
                switch(name)
                q = pipe.transformer.transformer_blocks[0].attn.to_q
                x = torch.randn(5, q.in_features)
                y = q.base_layer(x)
                for label in ["default", name]:

                    def get(side):
                        return self.params[
                            f"transformer_blocks.0.attn.to_q.lora_{side}.{label}.weight"
                        ].detach()

                    y = y + F.linear(F.linear(x, get("A")), get("B"))
                torch.testing.assert_close(q(x), y)
            with self.assertRaises(ValueError):
                switch(None)
            a, b = (folder / p / adapter.filename for p in CLASSES[:2])
            a.write_bytes(b.read_bytes())
            with self.assertRaisesRegex(ValueError, "adapter mismatch"):
                adapter.checkpoint(folder, cfg)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                restore_weights(folder, state, target, receipt)
