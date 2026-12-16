"""Class-conditioned textual inversion for Qwen-Image-2.1 image editing.

Replace the single 'pattern' lookup in the common instruction with one learned
vector per fabric. The embedding enters Qwen3-VL before contextualization.
No full hidden-state delta, no updates to vision, text, VAE or DiT weights.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image
from torch import nn

from qwen_compat import pack_latents, unpack_latents
from zju_common import atomic_json, digest, read, require
from zju_protocol import GRID, GUIDE_SLOTS, LATENT_CHANNELS, REAL_IDS, TARGET_TOKENS
from zju_tokens import FabricTokens
from zju_vae import add_vae, default_model, pipeline, resolve_vae


def pixel_tensor(im):
    x = torch.from_numpy(np.array(im.convert("RGBA"))).float() / 127.5 - 1.0
    return x.permute(2, 0, 1)[None, :, None].contiguous().to("cuda:0", torch.bfloat16)


def cache_pairs(pipe, tokens, data):
    rows = [r for r in read(data / "manifest.json") if r["split"] == "train"]
    expected = {key for key, split in REAL_IDS.items() if split == "train"}
    if len(rows) != len(expected) or {r["key"] for r in rows} != expected:
        raise ValueError("Expected the four six-shot support sets")
    dtype = torch.bfloat16
    mean = torch.tensor(pipe.vae.config.latents_mean, device="cuda:0").view(1, LATENT_CHANNELS, 1, 1, 1)
    invstd = 1.0 / torch.tensor(pipe.vae.config.latents_std, device="cuda:0").view(
        1, LATENT_CHANNELS, 1, 1, 1
    )
    cached = []
    with torch.no_grad():
        for r in rows:
            folder = data / "pairs" / r["key"]
            cond = Image.open(folder / "guide.png").convert("RGBA")
            target = Image.open(folder / "target.png").convert("RGBA")
            state = pipe.vae.encode(pixel_tensor(target)).latent_dist.sample()
            ref = pipe.vae.encode(pixel_tensor(cond)).latent_dist.mode()
            require(
                state.shape == ref.shape == (1, LATENT_CHANNELS, 1, GRID, GRID), "Unexpected latent shape"
            )
            cached.append((cond, ((ref - mean) * invstd).to(dtype), ((state - mean) * invstd).to(dtype)))
        orig = pipe.encode_prompt(rows[0]["caption"], image=[cached[0][0]], device="cuda:1")[0]
        tokens.label = rows[0]["label"]
        same = pipe.encode_prompt(rows[0]["caption"], image=[cached[0][0]], device="cuda:1")[0]
        init_diff = (orig - same).abs().max().item()
        require(init_diff == 0, "Initial token differs from the original embedding")
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    return rows, cached, init_diff


def token_step(pipe, tokens, optimizer, r, cached):
    cond, xref, x = cached
    tokens.label = r["label"]
    optimizer.zero_grad(set_to_none=True)
    e, m, pad = pipe.encode_prompt(r["caption"], image=[cond], device="cuda:1")
    require(
        e.requires_grad and int(pad.sum()) == GUIDE_SLOTS,
        "Missing prompt gradient or invalid guide slots",
    )
    noise = torch.randn_like(x)
    idx = int(torch.rand(1).item() * pipe.scheduler.config.num_train_timesteps)
    t = pipe.scheduler.timesteps[idx : idx + 1].to(x.device)
    sigma = pipe.scheduler.sigmas[idx].to(x.device, x.dtype)
    xt = (1 - sigma) * x + sigma * noise

    imgmask = torch.cat([pad, pad.new_ones((1, GUIDE_SLOTS))], 1).to(x.device)
    pred = pipe.transformer(
        hidden_states=torch.cat([pack_latents(pipe, xref), pack_latents(pipe, xt)], 1),
        encoder_hidden_states=e.to(x.device),
        encoder_hidden_states_mask=None if m is None else m.to(x.device),
        timestep=t / 1000,
        img_shapes=[[(1, GRID, GRID), (1, GRID, GRID)]],
        img_mask=imgmask,
        return_dict=False,
    )[0][:, -TARGET_TOKENS:]
    velocity = unpack_latents(pipe, pred)
    loss = (velocity.float() - (noise - x).float()).square().mean()
    loss.backward()
    grad = nn.utils.clip_grad_norm_(tokens.bank.parameters(), 1.0, error_if_nonfinite=True)
    require(grad.item() > 0 and loss.isfinite(), "Invalid loss or token gradient")
    optimizer.step()
    return sigma, loss, grad


def write_tokens(a, pipe, tokens, vae, step, init_diff):
    for module in [pipe.transformer, pipe.text_encoder, pipe.vae]:
        require(
            not any(p.grad is not None or p.requires_grad for p in module.parameters()),
            "Frozen base received gradients",
        )
    path = a.out / "tokens.safetensors"
    tokens.save(path)
    updates = {k: float((v.detach() - tokens.initial).norm()) for k, v in tokens.bank.items()}
    require(all(x > 0 for x in updates.values()), "One or more tokens did not change")
    result = dict(
        vae=vae.identity,
        steps=step,
        seed=a.seed,
        lr=a.lr,
        token_id=tokens.token_id,
        initial_embed_error=init_diff,
        trainable=sum(p.numel() for p in tokens.bank.parameters()),
        update_norm=updates,
        peak_mib=[torch.cuda.max_memory_allocated(i) / 2**20 for i in range(2)],
        sha256=digest(path),
    )
    atomic_json(a.out / "train_receipt.json", result)
    print(result)


def train(a):
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select two devices for the frozen DiT and Qwen3-VL")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    vae = resolve_vae(a.model, a.vae)
    pipe = pipeline(QwenImage21Pipeline, a.model, vae, torch.bfloat16)
    pipe.text_encoder.to("cuda:1").eval().requires_grad_(False)
    pipe.vae.to("cuda:0").eval().requires_grad_(False)
    pipe.transformer.to("cuda:0").eval().requires_grad_(False)
    pipe.transformer.enable_gradient_checkpointing()
    tokens = FabricTokens(pipe)
    optimizer = torch.optim.Adam(tokens.bank.parameters(), lr=a.lr)
    rows, cached, init_diff = cache_pairs(pipe, tokens, a.data)
    start = time.monotonic()
    step = 0
    for epoch in range(a.epochs):
        order = list(range(len(rows)))
        # Match both shuffles in the upstream batch-size-one bucket sampler.
        rng.shuffle(order)
        rng.shuffle(order)
        for j in order:
            r = rows[j]
            sigma, loss, grad = token_step(pipe, tokens, optimizer, r, cached[j])
            step += 1
            with (a.out / "steps.jsonl").open("a") as fh:
                print(
                    json.dumps(
                        dict(
                            step=step,
                            key=r["key"],
                            sigma=float(sigma),
                            loss=loss.item(),
                            grad=grad.item(),
                        )
                    ),
                    file=fh,
                )
            if step == 1 or step % 12 == 0:
                print(
                    step,
                    r["key"],
                    loss.item(),
                    grad.item(),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    write_tokens(a, pipe, tokens, vae, step, init_diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=5)
    train(p.parse_args())
