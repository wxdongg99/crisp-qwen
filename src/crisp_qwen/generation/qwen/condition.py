"""Optional spatial conditioning of the velocity prediction."""

import math
from contextlib import contextmanager
import torch
from crisp_qwen.core.geometry import TAIL_COUNT, TARGET_TOKENS

PROMPT = "a photo of sks defect"


def add_coverage(hidden, coverage, projection):
    """A prefill ends with the target. A cached decode contains only the target."""
    if coverage.shape != (hidden.shape[0], TARGET_TOKENS) or hidden.size(1) < TARGET_TOKENS:
        raise ValueError("Expected one 16x16 coverage map per target")
    delta = projection(coverage.unsqueeze(-1).float()).to(hidden.dtype)
    return torch.cat([hidden[:, :-TARGET_TOKENS], hidden[:, -TARGET_TOKENS:] + delta], dim=1)


@contextmanager
def spatial_condition(net, coverage):
    """Scope a mask to one forward or one whole denoising loop, including both CFG branches."""
    if not hasattr(net, "lfp_projection"):
        yield
        return
    if net.gradient_checkpointing:
        raise ValueError("A scoped input hook cannot be used with backward recomputation")

    def inject(module, args, kwargs):
        kwargs["hidden_states"] = add_coverage(kwargs["hidden_states"], coverage, net.lfp_projection)
        return args, kwargs

    handle = net.transformer_blocks[-TAIL_COUNT].register_forward_pre_hook(inject, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


def adamw_parameters(params, projection_lr):
    """Preserve the original optimizer layout unless the new layer has its own LR."""
    if projection_lr is None:
        return list(params.values())
    name = "lfp_projection.weight"
    if name not in params or not math.isfinite(projection_lr) or projection_lr <= 0:
        raise ValueError("A positive projection LR requires spatial conditioning")
    return [
        {"params": [p for k, p in params.items() if k != name]},
        {"params": [params[name]], "lr": projection_lr},
    ]
