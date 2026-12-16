"""CPU integration tests for the pinned Qwen API. No weights or network access."""

from tests import require_qwen

require_qwen()


import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from qwen_compat import (
    QwenImage21KVCache,
    calculate_shift,
    collate_lora_metadata,
    prefix_segments,
    retrieve_timesteps,
)
from PIL import Image

from zju_edit import BatchEdit, stack
from zju_flow import FlowStep, configure_lora
from zju_protocol import CLASSES, GRID, GUIDE_SLOTS, IMAGE_SIZE, LATENT_CHANNELS, TARGET_TOKENS
from zju_tail import configure_tail, spatial_condition
from zju_tokens import FabricTokens


class QwenContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = QwenImage21Transformer2DModel(
            num_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            context_in_dim=32,
            axes_dims_rope=(4, 6, 6),
        )
        z = torch.randn(1, TARGET_TOKENS, LATENT_CHANNELS)
        self.bank = dict(
            condition=z,
            target=z.clone(),
            mask=torch.rand(1, TARGET_TOKENS),
            img_mask=torch.tensor([[False, *([True] * GUIDE_SLOTS), False, *([True] * GUIDE_SLOTS)]]),
            prompt=torch.randn(1, GUIDE_SLOTS + 2, 32),
        )

    def test_unpatched_latents_round_trip_and_token_only_step(self):
        from qwen_compat import pack_latents, unpack_latents
        from train_zju_tokens import token_step

        pipe = object.__new__(QwenImage21Pipeline)
        pipe.vae_scale_factor = 16
        batch = torch.randn(2, LATENT_CHANNELS, 1, GRID, GRID)
        z = pack_latents(pipe, batch)
        self.assertEqual(z.shape, (2, TARGET_TOKENS, LATENT_CHANNELS))
        self.assertTrue(torch.equal(unpack_latents(pipe, z), batch))
        bank = torch.nn.ParameterDict({"pattern16": torch.nn.Parameter(torch.ones(1))})
        tokens = SimpleNamespace(bank=bank)
        before = bank["pattern16"].detach().clone()
        pipe.encode_prompt = lambda *a, **kw: (bank[tokens.label], None, torch.ones((1, GUIDE_SLOTS)))
        pipe.scheduler = SimpleNamespace(
            config=SimpleNamespace(num_train_timesteps=1),
            timesteps=torch.ones(1),
            sigmas=torch.tensor([0.25]),
        )
        pipe.transformer = lambda **kw: (kw["hidden_states"] * kw["encoder_hidden_states"],)
        opt = torch.optim.Adam(bank.parameters(), lr=0.001)
        sigma, loss, grad = token_step(
            pipe, tokens, opt, dict(caption="pattern16", label="pattern16"), (None, batch[:1], batch[1:])
        )
        self.assertTrue(sigma == 0.25 and grad > 0 and loss.isfinite())
        self.assertFalse(torch.equal(before, bank["pattern16"]))

    def test_prefix_segments_do_not_consume_target_tokens(self):
        ids = torch.tensor([-1, -1, 0, 0, -1, 1, 1, 1])
        self.assertEqual(prefix_segments(ids, 5), [(0, 2, True), (2, 4, False), (4, 5, True)])
        self.assertEqual(prefix_segments(ids, 0), [])

    def test_shift_and_custom_scheduler_timesteps(self):
        from diffusers import FlowMatchEulerDiscreteScheduler

        self.assertAlmostEqual(calculate_shift(256), 0.5)
        self.assertAlmostEqual(calculate_shift(4096), 1.15)
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        times, count = retrieve_timesteps(scheduler, 3, "cpu", sigmas=[1.0, 0.5, 0.25], mu=0.0)
        self.assertEqual(count, 3)
        torch.testing.assert_close(times, torch.tensor([1000.0, 500.0, 250.0]))
        with self.assertRaises(ValueError):
            retrieve_timesteps(scheduler, 3, "cpu", timesteps=[2, 1], sigmas=[1.0, 0.5])

    def test_lora_metadata_roundtrip_fields(self):
        net, _ = configure_lora(self.net)
        data = collate_lora_metadata({"transformer": net, "text_encoder": None})
        self.assertEqual(set(data), {"transformer_lora_adapter_metadata"})
        cfg = data["transformer_lora_adapter_metadata"]
        self.assertEqual((cfg["r"], cfg["lora_alpha"]), (8, 8))
        self.assertEqual(set(cfg["target_modules"]), {"to_q", "to_k", "to_v", "to_out.0"})

    def test_lora_static_matches_reference_forward_and_backward(self):
        net, params = configure_lora(self.net)
        self.assertTrue(params and all("lora_" in k for k in params))
        flow = FlowStep(net, self.bank, "global")
        b = self.bank
        data = [b[k] for k in ("condition", "target", "prompt", "mask")]
        data += [torch.randn_like(b["target"]), torch.tensor([0.6]), torch.tensor([0.6])]

        def evaluate(ref):
            net.zero_grad(set_to_none=True)
            stats = flow.compute(data, reference=ref)
            stats[0].backward()
            return stats.detach(), [p.grad.clone() for p in params.values()]

        expected = evaluate(True)
        self.assertGreater(sum(float(t.abs().sum()) for t in expected[1]), 0)
        torch.testing.assert_close(evaluate(False), expected, rtol=1e-5, atol=1e-6)

    def test_tail_zero_init_and_cached_decoding(self):
        x = torch.cat([self.bank["condition"], self.bank["target"]], 1)

        def predict(x, cache=None, mode=None):
            return self.net(
                hidden_states=x,
                timestep=torch.tensor([0.25]),
                encoder_hidden_states=self.bank["prompt"],
                img_mask=self.bank["img_mask"],
                img_shapes=[[(1, GRID, GRID)] * 2],
                kv_cache=cache,
                kv_cache_mode=mode,
                return_dict=False,
            )[0][:, -TARGET_TOKENS:]

        baseline = predict(x).detach()
        trainable = configure_tail(self.net, True)
        self.assertNotIn("img_in.weight", trainable)
        self.assertEqual(self.net.lfp_projection.out_features, self.net.inner_dim)
        with spatial_condition(self.net, self.bank["mask"]):
            prediction = predict(x)
            torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
            prediction.square().mean().backward()
            self.assertGreater(float(self.net.lfp_projection.weight.grad.abs().sum()), 0)
            with torch.no_grad():
                self.net.lfp_projection.weight.normal_()
                cache = QwenImage21KVCache(len(self.net.transformer_blocks))
                predict(x, cache, "extract")
                x[:, -TARGET_TOKENS:] *= 0.8
                torch.testing.assert_close(predict(x, cache, "cached"), predict(x), atol=1e-5, rtol=1e-5)

    def test_batch_edit_distinct_guides_and_layout_lifetime(self):
        pipe = object.__new__(BatchEdit)
        pipe.guides = [Image.new("RGB", IMAGE_SIZE)] * 2
        pipe.image_processor = SimpleNamespace(preprocess=lambda *a, **k: torch.ones(1, 4, 2, 2))
        with patch.object(QwenImage21Pipeline, "prepare_latents", return_value=None) as call:
            pipe.prepare_latents([torch.zeros(1, 4, 1, 2, 2)], 2)
            pixels = call.call_args.args[0][0]
            self.assertEqual(pixels[:, 0, 0, 0, 0].tolist(), [0, 1])
        state = SimpleNamespace(layouts={}, _execution_device="cpu")
        text = self.bank["prompt"]
        pad = self.bank["img_mask"][:, :-GUIDE_SLOTS]
        one = stack(state, [(text, None, pad)])
        two = stack(state, [(text, None, ~pad)])
        self.assertTrue(torch.equal(state.layouts[one], pad))
        self.assertTrue(torch.equal(state.layouts[two], ~pad))
        with self.assertRaises(ValueError):
            stack(state, [(text, None, pad), (text, None, ~pad)])

    def test_fabric_embedding_changes_only_the_selected_occurrence(self):
        table = torch.nn.Embedding(4, 3)
        pipe = SimpleNamespace(
            text_encoder=SimpleNamespace(get_input_embeddings=lambda: table),
            processor=SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda *a, **k: [1])),
        )
        tokens = FabricTokens(pipe)
        self.addCleanup(tokens.handle.remove)
        ids = torch.tensor([[0, 1, 2]])
        original = table(ids)
        tokens.label = CLASSES[0]
        torch.nn.init.constant_(tokens.bank[tokens.label], 42)
        actual = table(ids)
        torch.testing.assert_close(original[:, ::2], actual[:, ::2])
        self.assertTrue(torch.all(actual[:, 1] == 42))
        with self.assertRaises(ValueError):
            table(torch.tensor([[1, 1]]))
