"""Small independent scalar checks for the batched LoRA optimizer."""

import copy
import math
import unittest

import torch
from crisp_qwen.generation.adapters.muon import LoRAMuon


def scalar_step(w, grad, momentum, lr):
    # PyTorch v2.10.0 / torch/optim/_muon.py, match_rms_adamw.
    momentum.lerp_(grad, 1.0 - 0.95)
    x = grad.lerp(momentum, 0.95).bfloat16()
    tall = w.size(0) > w.size(1)
    if tall:
        x = x.T
    x = x / x.norm().clamp_min(1e-7)
    for _ in range(5):
        a = x @ x.T
        b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, b, x, beta=3.4445)
    w.mul_(1 - lr * 1e-4).add_(x.T if tall else x, alpha=-lr * 0.2 * math.sqrt(max(w.shape)))


class OptimizerTest(unittest.TestCase):
    def test_rectangular_and_zero(self):
        torch.manual_seed(4)
        params = [
            torch.nn.Parameter(torch.randn(shape)) for shape in [(8, 4096), (4096, 8), (8, 4096), (3, 3)]
        ]
        reference = [p.detach().clone() for p in params]
        moments = [torch.zeros_like(p) for p in params]
        opt = LoRAMuon(params, lr=1e-4, weight_decay=1e-4)
        for j in range(4):
            for p, ref, mom in zip(params, reference, moments):
                p.grad = torch.randn_like(p) if j else torch.zeros_like(p)
                scalar_step(ref, p.grad, mom, 1e-4)
            opt.step()
            for p, ref, mom in zip(params, reference, moments):
                self.assertTrue(p.isfinite().all())
                torch.testing.assert_close(p, ref, rtol=0, atol=1e-6)
                torch.testing.assert_close(opt.state[p]["momentum_buffer"], mom)
                self.assertEqual(opt.state[p]["step"], j + 1)

    def test_matrix_only(self):
        with self.assertRaises(ValueError):
            LoRAMuon([torch.nn.Parameter(torch.ones(5))], lr=1e-4)

    def test_resume(self):
        p = torch.nn.Parameter(torch.randn(8, 64))
        opt = LoRAMuon([p], lr=1e-4)
        p.grad = torch.randn_like(p)
        opt.step()
        q = torch.nn.Parameter(p.detach().clone())
        restarted = LoRAMuon([q], lr=1e-4)
        restarted.load_state_dict(copy.deepcopy(opt.state_dict()))
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        opt.step()
        restarted.step()
        self.assertTrue(torch.equal(p, q))
        self.assertTrue(
            torch.equal(opt.state[p]["momentum_buffer"], restarted.state[q]["momentum_buffer"])
        )
        self.assertEqual(restarted.state[q]["step"], 2)
