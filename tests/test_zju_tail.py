"""CPU invariants for the tail, mask-conditioned inference and prompt noise."""

from tests import require_qwen

require_qwen()


from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import torch

from crisp_qwen.generation.qwen.views import digest, validate_views
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.generation.qwen.regional import guide_velocity
from crisp_qwen.generation.adapters.tail import (
    add_coverage,
    adamw_parameters,
    load_tail,
    perturb_text,
    save_tail,
    spatial_condition,
)


class Block(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states


class TailTests(unittest.TestCase):
    def test_validate_views_protects_split_and_schedule(self):
        rows = [
            dict(split=split, key=f"{label}_{i:03}", view=v)
            for split, ids, count in (("train", range(1, 7), 2), ("val", range(7, 10), 1))
            for label in CLASSES
            for i in ids
            for v in range(count)
        ]
        self.assertEqual(validate_views(rows, 2), 48)
        with self.assertRaises(ValueError):
            validate_views([rows[1], rows[0]] + rows[2:], 2)
        rows[-1]["key"] = rows[0]["key"]
        with self.assertRaises(ValueError):
            validate_views(rows, 2)

    def test_noise_only_modifies_user_text_and_scales_with_rms(self):
        x = torch.tensor([100, 2, 6, 100], dtype=torch.float32)[None, :, None].expand(1, 4, 4096)
        selected = torch.tensor([[False, True, True, False]])
        gen = torch.Generator().manual_seed(23)
        y = perturb_text(x, selected, 0.05, gen)
        self.assertTrue(torch.equal(y, perturb_text(x, selected, 0.05, gen.manual_seed(23))))
        self.assertTrue(torch.equal(x[~selected], y[~selected]))
        self.assertTrue(torch.equal(perturb_text(x, selected, 0, gen), x))
        self.assertAlmostEqual(float((y - x)[0, 1].std()), 0.1, delta=0.005)
        self.assertAlmostEqual(float((y - x)[0, 2].std()), 0.3, delta=0.015)
        with self.assertRaises(ValueError):
            perturb_text(x, selected, -1, gen)

    def test_projection_zero_init_allows_grad_and_keeps_prefix(self):
        proj = torch.nn.Linear(1, 4, bias=False)
        torch.nn.init.zeros_(proj.weight)
        x = torch.randn(2, 512, 4)
        m = torch.zeros((2, 256))
        m[0, 1] = 1
        m[1, 130] = 0.5
        y = add_coverage(x, m, proj)
        self.assertTrue(torch.equal(x, y))
        y.sum().backward()
        torch.testing.assert_close(proj.weight.grad, torch.full((4, 1), 1.5))
        torch.nn.init.ones_(proj.weight)
        y = add_coverage(x, m, proj)
        self.assertTrue(torch.equal(x[:, :256], y[:, :256]))
        torch.testing.assert_close(y[:, -256:] - x[:, -256:], m.unsqueeze(-1).expand(2, 256, 4))
        with self.assertRaises(ValueError):
            add_coverage(x, m[:1], proj)

    def test_prefill_and_decode_share_only_target_residual(self):
        block = Block()
        net = SimpleNamespace(
            transformer_blocks=[None] * 30 + [block, None],
            lfp_projection=torch.nn.Linear(1, 3, bias=False),
            gradient_checkpointing=False,
        )
        torch.nn.init.ones_(net.lfp_projection.weight)
        x = torch.randn(1, 541, 3)
        m = torch.ones(1, 256)
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            with spatial_condition(net, m):
                a = block(hidden_states=x)
                b = block(hidden_states=x[:, -256:])
                self.assertTrue(torch.equal(a[:, -256:], b))
                self.assertTrue(torch.equal(b, x[:, -256:] + 1))
                raise RuntimeError("cleanup")
        self.assertTrue(torch.equal(block(hidden_states=x), x))
        net.gradient_checkpointing = True
        with self.assertRaises(ValueError), spatial_condition(net, m):
            pass

    def test_spatial_guidance_endpoints_transition_and_uniform_parity(self):
        neg = torch.full((1, 3, 4), 2.0)
        pos = torch.full_like(neg, 4)
        m = torch.tensor([[0, 0.25, 1.0]])
        out = guide_velocity(pos, neg, m, 5, 1)
        torch.testing.assert_close(out[0, :, 0], torch.tensor([4, 6, 12.0]))
        self.assertTrue(torch.equal(guide_velocity(pos, neg, m, 3, 3), neg + 3 * (pos - neg)))
        self.assertTrue(torch.equal(guide_velocity(pos, neg, m, 1, 1), pos))
        with self.assertRaises(ValueError):
            guide_velocity(pos, neg, m, float("nan"), 1)

    def test_only_projection_uses_override_lr(self):
        layer, proj = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2, 1))
        params = {"transformer_blocks.30.example": layer, "lfp_projection.weight": proj}
        groups = adamw_parameters(params, 5e-4)
        opt = torch.optim.AdamW(groups, lr=5e-6)
        self.assertEqual([g["lr"] for g in opt.param_groups], [5e-6, 5e-4])
        self.assertIs(opt.param_groups[0]["params"][0], layer)
        self.assertIs(opt.param_groups[1]["params"][0], proj)
        self.assertEqual(adamw_parameters(params, None), [layer, proj])
        with self.assertRaises(ValueError):
            adamw_parameters({"some_layer": layer}, 0.001)

    def test_checkpoint_requires_exact_keyset_and_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tail.safetensors"
            params = {"lfp_projection.weight": torch.nn.Parameter(torch.rand(6, 1))}
            save_tail(params, path)
            sha = digest(path)
            copied = {"lfp_projection.weight": torch.zeros(6, 1)}
            load_tail(copied, path, sha)
            self.assertTrue(torch.equal(copied["lfp_projection.weight"], params["lfp_projection.weight"]))
            with self.assertRaises(ValueError):
                load_tail({}, path, sha)
            with self.assertRaises(ValueError):
                load_tail(copied, path, "wrong")
