"""Two-branch Qwen editing with an LFP-weighted guidance field on target tokens."""

import math

import numpy as np
import torch
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

from zju_protocol import GRID, GUIDE_SLOTS, LATENT_CHANNELS, SIZE, TARGET_TOKENS
from zju_tail import spatial_condition


def guide_velocity(pos, neg, coverage, inside, outside):
    if not all(math.isfinite(s) and s >= 0 for s in (inside, outside)):
        raise ValueError("CFG must be finite and nonnegative")
    if pos.shape != neg.shape or pos.shape[:2] != coverage.shape:
        raise ValueError("Unpaired regional guidance")
    if inside == outside:
        return neg + inside * (pos - neg)
    scale = outside + (inside - outside) * coverage
    return neg + scale.unsqueeze(-1).to(pos.dtype) * (pos - neg)


def schedule(pipe, steps, device):
    cfg = pipe.scheduler.config
    shift = calculate_shift(
        TARGET_TOKENS,
        cfg.get("base_image_seq_len", 256),
        cfg.get("max_image_seq_len", 4096),
        cfg.get("base_shift", 0.5),
        cfg.get("max_shift", 1.15),
    )
    sigmas = pipe.config.sample_sigmas
    if sigmas is None:
        sigmas = np.linspace(1.0, 1 / steps, steps)
    times, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=shift)
    if len(times) != steps:
        raise ValueError("Unexpected Qwen scheduler length")
    pipe.scheduler.set_begin_index(0)
    return times


def generators(seeds):
    return [torch.Generator("cuda").manual_seed(s) for s in seeds]


@torch.no_grad()
def sample(pipe, prompts, seeds, coverage, steps, scales):
    """Use BatchEdit's per-sample guide preparation and separate positive/negative KV caches."""
    net = pipe.transformer
    n = len(seeds)
    if not net.config.causal_condition or coverage.shape != (n, TARGET_TOKENS) or len(prompts) != 2:
        raise ValueError("Expected two branches and 256 target positions per example")
    first = pipe.image_processor.preprocess(pipe.guides[0], width=SIZE, height=SIZE).unsqueeze(2)
    latents, guides = pipe.prepare_latents(
        [first], n, LATENT_CHANNELS, SIZE, SIZE, prompts[0].dtype, prompts[0].device, generators(seeds)
    )
    branches = []
    for text in prompts:
        pad = pipe.layouts[text]
        slots = torch.cat((pad, pad.new_ones((n, GUIDE_SLOTS))), dim=1)
        branches.append((text, slots, QwenImage21KVCache(len(net.transformer_blocks))))
    times = schedule(pipe, steps, latents.device)
    with spatial_condition(net, coverage):
        for i, t in enumerate(times):
            x = torch.cat((guides, latents), dim=1)
            velocities = []
            for text, slots, cache in branches:
                result = net(
                    hidden_states=x,
                    timestep=t.expand(n).to(latents.dtype) / 1000,
                    encoder_hidden_states=text,
                    img_shapes=[[(1, GRID, GRID), (1, GRID, GRID)]] * n,
                    img_mask=slots,
                    kv_cache=cache,
                    kv_cache_mode="cached" if i else "extract",
                    return_dict=False,
                )[0]
                velocities.append(result[:, -TARGET_TOKENS:])
            v = guide_velocity(*velocities, coverage, *scales)
            latents = pipe.scheduler.step(v, t, latents, return_dict=False)[0]
    if not torch.isfinite(latents).all():
        raise FloatingPointError("Invalid samples")
    return latents


@torch.no_grad()
def parity_check(pipe, prompts, seeds, coverage):
    """Exercise both prefill and cached decode against Diffusers before rendering a bank."""
    with spatial_condition(pipe.transformer, coverage):
        ref = pipe(
            image=pipe.guides[0],
            prompt_embeds=prompts[0],
            negative_prompt_embeds=prompts[1],
            true_cfg_scale=3.0,
            generator=generators(seeds),
            width=SIZE,
            height=SIZE,
            output_resolution=SIZE,
            num_inference_steps=2,
            use_kv_cache=True,
            output_type="latent",
        ).images
    candidate = sample(pipe, prompts, seeds, coverage, 2, (3.0, 3.0))
    torch.testing.assert_close(candidate, ref, atol=0, rtol=0)
    return float((candidate - ref).abs().max())


def decode(pipe, latents):
    z = pipe._unpack_latents(latents, SIZE, SIZE, pipe.vae_scale_factor).to(pipe.vae.dtype)
    mean = z.new_tensor(pipe.vae.config.latents_mean).view(1, LATENT_CHANNELS, 1, 1, 1)
    std = z.new_tensor(pipe.vae.config.latents_std).view(1, LATENT_CHANNELS, 1, 1, 1)
    rgb = pipe.vae.decode(z * std + mean, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(rgb, output_type="pil")
