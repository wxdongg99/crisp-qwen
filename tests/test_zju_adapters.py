"""Adapter dispatch, export and recovery against tiny CPU-only Qwen blocks."""

from tests import require_qwen

require_qwen()


import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from safetensors.torch import load_file

from crisp_qwen.generation.adapters.registry import LoRA, restore_weights
from crisp_qwen.generation.adapters.dit import Tail
from crisp_qwen.generation.adapters.base import TailOptions
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.flow import configure_lora
from crisp_qwen.core.geometry import GUIDE_SLOTS
from crisp_qwen.generation.adapters.tail import PROMPT


def tiny():
    return QwenImage21Transformer2DModel(
        num_layers=2,
        attention_head_dim=16,
        num_attention_heads=2,
        context_in_dim=32,
        axes_dims_rope=(4, 6, 6),
    )


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check_restore(self, adapter, net, params, config):
        path = self.root / adapter.filename
        saved = adapter.save(net, params, path, None, config)
        receipt = {"adapter_sha": digest(path)}
        expected = {k: v.detach().clone() for k, v in params.items()}
        state = dict(config=config, trainable={k: v.clone() for k, v in saved.items()} if saved else None)
        with torch.no_grad():
            for p in params.values():
                p.zero_()
        restore_weights(self.root, state, params, receipt)
        self.assertTrue(all(torch.equal(params[k], v) for k, v in expected.items()))
        with self.assertRaises(ValueError):
            restore_weights(self.root, state, params, {"adapter_sha": "bad"})
        return path

    def test_lora_repeatable_metadata_and_training_state(self):
        adapter = LoRA(TailOptions("tiny"))
        with patch(
            "crisp_qwen.generation.adapters.lora.model_with_lora", return_value=configure_lora(tiny())
        ):
            net, params, cfg = adapter.attach({}, None)
        self.assertEqual(len(params), 16)
        path = self.check_restore(adapter, net, params, dict(cfg, tune="lora"))
        sha = digest(path)
        self.assertEqual(len(load_file(path)), len(params))
        adapter.save(net, params, path, None, cfg)
        self.assertEqual(sha, digest(path))
        self.assertEqual(adapter.prompt({"caption": "per pattern"}, cfg), "per pattern")
        with self.assertRaises(ValueError):
            LoRA(TailOptions("tiny", storage="compact"))

    def test_independent_lora_activates_only_target_and_checks_digest(self):
        net, params = configure_lora(tiny())
        routes = {}
        for i, pattern in enumerate(("pattern16", "pattern17"), start=1):
            LoRA(TailOptions("tiny", pattern=pattern))
            folder = self.root / pattern
            path = folder / LoRA.filename
            with torch.no_grad():
                for param in params.values():
                    param.fill_(i)
            LoRA.save(net, params, path, None, {})
            routes[pattern] = dict(checkpoint=str(folder), weight_sha=digest(path))
        pipe = QwenImage21Pipeline(None, None, None, MagicMock(), tiny())
        spec = SimpleNamespace(routes=routes)
        switch = LoRA.load_for_inference(pipe, spec)
        for label in ("pattern16", "pattern17", "pattern16"):
            switch(label)
            self.assertEqual(pipe.get_active_adapters(), [label])
            layer = next(
                v for k, v in pipe.transformer.named_parameters() if "lora_A." + label + "." in k
            )
            self.assertTrue((layer == (1 if label == "pattern16" else 2)).all())
        probe = pipe.transformer.transformer_blocks[0].attn.to_q
        x = torch.ones(1, probe.in_features)
        adapted = probe(x)
        switch("qwen")
        torch.testing.assert_close(probe(x), probe.base_layer(x))
        self.assertFalse(torch.equal(adapted, probe(x)))
        switch("pattern16")
        torch.testing.assert_close(probe(x), adapted)
        routes["pattern18"] = dict(routes["pattern16"], weight_sha="corrupt")
        with self.assertRaises(ValueError):
            switch("pattern18")

    def test_base_after_lora_disables_then_reactivates_without_reloading(self):
        pipe = MagicMock()
        pipe.get_active_adapters.return_value = ["first"]
        switch = LoRA.load_for_inference(pipe, SimpleNamespace(routes=None, weights=self.root))
        switch("qwen")
        pipe.disable_lora.assert_not_called()
        switch("lora")
        switch("qwen")
        pipe.disable_lora.assert_called_once()
        switch("lora")
        pipe.enable_lora.assert_called_once()
        pipe.load_lora_weights.assert_called_once()

    def test_tail_without_projection_uses_global_sampler(self):
        from crisp_qwen.generation.qwen.cfg import run
        from crisp_qwen.core.io import atomic_json

        folder = self.root / "pattern16" / "step-00010"
        folder.mkdir(parents=True)
        atomic_json(folder.parent / "config.json", dict(tune="tail", pattern="pattern16", spatial=False))
        atomic_json(folder / "validation.json", dict(step=10, adapter_sha="test"))
        atomic_json(self.root / "preview.json", [dict(key="pattern16_000", label="pattern16")])
        a = SimpleNamespace(
            checkpoint=folder,
            tokens=None,
            pattern_root=None,
            pattern_step=None,
            model="model",
            vae="original",
            protocol=None,
            full=False,
            cfg=None,
            bank=None,
            data=self.root,
            dest=self.root / "out",
            scales=[3],
            steps=2,
            batch=1,
            shard=0,
            shards=1,
            limit=None,
            negative="",
            resume=False,
        )
        with patch("crisp_qwen.generation.qwen.cfg.resolve_vae"), patch(
            "crisp_qwen.generation.qwen.cfg.render"
        ) as render:
            run(a)
        spec = render.call_args.args[0]
        self.assertEqual((spec.kind, spec.guidance), ("tail", "global"))
        self.assertEqual(spec.routes[None]["checkpoint"], str(folder))
        self.assertTrue(Tail.needs_coverage({"spatial": True}))
        self.assertFalse(LoRA.needs_coverage({}))

    def test_tail_switch_restores_projection_and_weights(self):
        options = TailOptions("tiny", storage="full", text_noise=0.05)
        adapter = Tail(options)
        bank = {
            "text_positions": torch.tensor([[True, False]]),
            "img_mask": torch.zeros(1, 2 + GUIDE_SLOTS, dtype=torch.bool),
        }
        with patch.object(QwenImage21Transformer2DModel, "from_pretrained", return_value=tiny()):
            net, params, cfg = adapter.attach(bank, PROMPT, device="cpu")
        self.assertEqual(cfg["blocks"], [0, 1])
        self.assertTrue(adapter.eager and not options.eager)
        self.assertEqual(adapter.prompt({}, cfg), PROMPT)
        with torch.no_grad():
            net.lfp_projection.weight.fill_(0.25)
        path = self.check_restore(adapter, net, params, cfg)
        target = tiny()
        route = dict(checkpoint=str(self.root), weight_sha=digest(path))
        spec = SimpleNamespace(config=cfg, routes={"pattern16": route})
        switch = adapter.load_for_inference(SimpleNamespace(transformer=target), spec)
        switch("pattern16")
        for k, value in params.items():
            self.assertTrue(torch.equal(target.get_parameter(k), value))
        route["weight_sha"] = "changed"
        with self.assertRaises(ValueError):
            switch("pattern16")
