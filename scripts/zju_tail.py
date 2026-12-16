"""Qwen 2.1 last-two-block adaptation and target-only spatial conditioning."""

import math
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from zju_common import digest
from zju_protocol import TAIL_COUNT, TARGET_TOKENS

PROMPT = "a photo of sks defect"


def tail_indices(net):
    count = len(net.transformer_blocks)
    if count < TAIL_COUNT:
        raise ValueError("Too few transformer blocks")
    return list(range(count - TAIL_COUNT, count))


WEIGHTS = "dit_tail.safetensors"


def perturb_text(embeds, positions, ratio, generator):
    """Gaussian perturbation relative to each user token's RMS, with a separate RNG."""
    if ratio == 0:
        return embeds
    if positions.shape != embeds.shape[:2] or positions.dtype != torch.bool or not 0 < ratio <= 1:
        raise ValueError("Expected a text selector and a noise ratio in (0, 1]")
    x = embeds.float()
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    sigma = x.square().mean(-1, keepdim=True).sqrt() * ratio
    return torch.where(positions.unsqueeze(-1), (x + sigma * noise).to(embeds.dtype), embeds)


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


def configure_tail(net, spatial):
    if hasattr(net, "lfp_projection"):
        raise ValueError("Expected a fresh Qwen-Image-2.1 transformer")
    net.requires_grad_(False)
    for index in tail_indices(net):
        net.transformer_blocks[index].float().requires_grad_(True)
    if spatial:
        proj = torch.nn.Linear(
            1, net.inner_dim, bias=False, device=net.img_in.weight.device, dtype=torch.float32
        )
        torch.nn.init.zeros_(proj.weight)
        net.add_module("lfp_projection", proj)
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    return params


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


def save_tail(params, path):
    tensors = {k: p.detach().cpu().contiguous() for k, p in params.items()}
    if not all(p.isfinite().all() for p in tensors.values()):
        raise FloatingPointError("Non-finite DiT weights")
    save_file(tensors, str(path))


@torch.no_grad()
def load_tail(params, path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError("Changed DiT weights")
    tensors = load_file(str(path))
    if tensors.keys() != params.keys():
        raise ValueError("Missing or unexpected DiT block or mask projection")
    for name, p in params.items():
        value = tensors[name]
        if value.shape != p.shape or value.dtype != p.dtype or not value.isfinite().all():
            raise ValueError(f"Invalid tensor {name}")
        p.copy_(value)


class TailLoader:
    """Apply any number of independent exports to one pre-trained model, without chaining deltas."""

    def __init__(self, net, config):
        from zju_compact import initial_sha, reference

        if config["blocks"] != tail_indices(net):
            raise ValueError("Checkpoint and transformer depths differ")
        self.net = net
        self.config = config
        params = configure_tail(net, config["spatial"])
        self.keys = tuple(params)
        self.base = None
        if config.get("storage") == "compact":
            if initial_sha(params) != config["initial"]:
                raise ValueError("Incompatible pre-trained tail")
            self.base = reference(params)

    def load(self, folder, receipt):
        from zju_compact import DELTA, load_delta

        # Parameters may have moved to CUDA since construction.
        params = {name: self.net.get_parameter(name) for name in self.keys}
        if self.base is None:
            load_tail(params, folder / WEIGHTS, receipt["adapter_sha"])
        else:
            load_delta(params, self.base, folder / DELTA, receipt["adapter_sha"], self.config["initial"])
