"""Qwen 2.1 last-two-block adaptation and target-only spatial conditioning."""

from crisp_qwen.generation.qwen.condition import (
    PROMPT as PROMPT,
    adamw_parameters as adamw_parameters,
    spatial_condition as spatial_condition,
    add_coverage as add_coverage,
)

import torch
from safetensors.torch import load_file, save_file

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.geometry import TAIL_COUNT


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
        from crisp_qwen.generation.adapters.compact import initial_sha, reference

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
        from crisp_qwen.generation.adapters.compact import DELTA, load_delta

        # Parameters may have moved to CUDA since construction.
        params = {name: self.net.get_parameter(name) for name in self.keys}
        if self.base is None:
            load_tail(params, folder / WEIGHTS, receipt["adapter_sha"])
        else:
            load_delta(params, self.base, folder / DELTA, receipt["adapter_sha"], self.config["initial"])
