"""Matrix-only Muon for the FP32 LoRA factors in this experiment.

The update follows PyTorch 2.10's match_rms_adamw scheme. Matrices of one
shape share kernel launches, never a norm, Gram matrix or momentum buffer.
Reference: https://github.com/pytorch/pytorch/blob/v2.10.0/torch/optim/_muon.py
"""

from collections import defaultdict
import math

import torch


def directions(batch, iterations=5):
    """Orthogonalize independently, using the short dimension for the Gram matrix."""
    tall = batch.size(1) > batch.size(2)
    x = batch.bfloat16()
    if tall:
        x = x.transpose(1, 2)
    sizes = torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True)
    x = x / sizes.clamp_min(1e-7)
    for i in range(iterations):
        # cuBLAS chooses a different BF16 reduction for a batch of transposed
        # factors. Use the per-matrix product just for this first tall-factor Gram.
        if i == 0 and tall:
            gram = torch.stack([m @ m.T for m in x.unbind()])
        else:
            gram = torch.bmm(x, x.transpose(1, 2))
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return x.transpose(1, 2) if tall else x


class LoRAMuon(torch.optim.Optimizer):
    """Nesterov Muon with decoupled weight decay, specialized for dense LoRA matrices."""

    def __init__(self, params, lr, weight_decay=1e-4):
        if lr <= 0 or weight_decay < 0:
            raise ValueError("Expected positive LR and nonnegative weight decay")
        super().__init__(
            params,
            dict(
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.95,
                ns_steps=5,
                nesterov=True,
                adjust_lr_fn="match_rms_adamw",
            ),
        )
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2 or p.dtype != torch.float32:
                    raise ValueError("LoRAMuon expects FP32 matrix parameters")

    @torch.no_grad()
    def step(self, closure=None):
        result = None
        if closure is not None:
            with torch.enable_grad():
                result = closure()
        for group in self.param_groups:
            mu = group["momentum"]
            lr = group["lr"]
            batches = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("Expected dense gradients")
                state = self.state[p]
                if not state:
                    state.update(step=0, momentum_buffer=torch.zeros_like(p))
                state["step"] += 1
                batches[(p.device, p.shape)].append((p, p.grad, state["momentum_buffer"]))
            for (_, shape), items in batches.items():
                values, grads, buffers = zip(*items)
                torch._foreach_lerp_(buffers, grads, 1 - mu)
                lookahead = torch._foreach_lerp(grads, buffers, mu)
                update = directions(torch.stack(lookahead), group["ns_steps"])
                scale = 0.2 * math.sqrt(max(shape))
                torch._foreach_mul_(values, 1 - lr * group["weight_decay"])
                torch._foreach_add_(values, update.float().unbind(0), alpha=-lr * scale)
        return result
