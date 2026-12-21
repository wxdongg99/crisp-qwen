"""Fixed, held-out flow targets shared by online monitoring and offline mask evaluation."""

from collections import defaultdict
from statistics import mean

import numpy as np

from dataset_spec import component
from zju_common import digest, hash_bytes, read, require

# Indices in the unshifted training schedule. Keep the global panel index even in single-label jobs.
TIMES = (125, 375, 625, 875)
POSTERIOR_SEED = 150000
NOISE_SEED = 600000


def validation_ids(meta):
    """Apply the dataset split in source order, before filtering to a particular adapter."""
    rules = meta["dataset"]["splits"]
    ids = defaultdict(list)
    for i, row in enumerate(meta["rows"]):
        ids[row["group"]].append(i)
    require(ids.keys() == meta["groups"].keys() and ids, "Unexpected reference groups")
    val = {}
    for key, group in meta["groups"].items():
        category, defect = key.split("/")
        component(category)
        component(defect)
        ordered = ids[key]
        n = len(ordered) // rules["train_divisor"]
        require(
            n > 0
            and group["support"] == ordered[:n]
            and group["evaluation"] == ordered[n:]
            and all(
                meta["rows"][i]["role"] == ("support" if j < n else "evaluation")
                for j, i in enumerate(ordered)
            ),
            f"Inconsistent training split for {key}",
        )
        val[key] = ordered[n : n + rules["validation_limit"]]
        require(val[key], f"No validation samples for {key}")
    support = {r["pixels"] for r in meta["rows"] if r["role"] == "support"}
    require(
        not any(r["pixels"] in support for r in meta["rows"] if r["role"] == "evaluation"),
        "Training and evaluation pixels overlap",
    )
    return val


def references(panel):
    meta = read(panel / "manifest.json")
    ids = validation_ids(meta)
    path = panel / "reference.npy"
    raw = np.load(path, allow_pickle=False)
    require(
        digest(path) == meta["reference"]
        and raw.dtype == np.bool_
        and raw.shape == (len(meta["rows"]), 256, 256)
        and all(hash_bytes(v) == r["pixels"] for v, r in zip(raw, meta["rows"])),
        "Expected intact 256px reference masks",
    )
    return meta, raw, ids


def fixed_input(pipe, mask, index):
    """Encode once with dedicated generators. Four paired noisy inputs per reference."""
    import torch
    from qwen_compat import pack_latents

    require(len(pipe.scheduler.timesteps) == 1000, "Unexpected flow scheduler")
    x = torch.from_numpy(mask).cuda().view(1, 1, 256, 256).float()
    rgba = (
        torch.cat([x.expand(-1, 3, -1, -1), torch.ones_like(x)], 1).mul(2).sub(1).bfloat16().unsqueeze(2)
    )
    config = pipe.vae.config

    def channels(values):
        return torch.tensor(values, device="cuda").view(1, config.z_dim, 1, 1, 1)

    def rng(seed):
        return torch.Generator(device="cuda").manual_seed(seed + index)

    z = pipe.vae.encode(rgba).latent_dist.sample(generator=rng(POSTERIOR_SEED))
    z = (z - channels(config.latents_mean)) * (1.0 / channels(config.latents_std))
    z = z.bfloat16().expand(len(TIMES), -1, -1, -1, -1)
    noise = torch.randn(z.shape, dtype=z.dtype, device="cuda", generator=rng(NOISE_SEED))
    times = pipe.scheduler.timesteps[list(TIMES)].cuda()
    sigma = pipe.scheduler.sigmas[list(TIMES)].to("cuda", z.dtype)[:, None, None, None, None]
    tokens = pack_latents(pipe, (1.0 - sigma) * z + sigma * noise)
    return tokens, noise - z, times / 1000, sigma.flatten()


def velocity_error(net, prompt, batch):
    """One MSE per (noise level, spatial position). There are no condition images."""
    import torch

    tokens, target, times, _ = batch
    n, _, _, h, w = target.shape
    slots = h * w // 4
    pads = torch.zeros((n, prompt.shape[1] + slots), device=target.device, dtype=torch.bool)
    pads[:, -slots:] = True
    with torch.autocast(device_type=target.device.type, dtype=target.dtype, enabled=target.is_cuda):
        pred = net(
            hidden_states=tokens,
            encoder_hidden_states=prompt.repeat(n, 1, 1),
            encoder_hidden_states_mask=None,
            timestep=times,
            img_shapes=[[(1, h, w)]] * n,
            img_mask=pads,
            return_dict=False,
        )[0]
    # Qwen 2.1 targets are unpatched, one token per latent position.
    pred = pred[:, -tokens.shape[1] :]
    require(pred.shape == tokens.shape, "Wrong velocity layout")
    pred = pred.transpose(1, 2).reshape_as(target)
    return (pred.float() - target.float()).square().mean((1, 2)).flatten(1).double()


def build_cache(panel, model, expected_manifest):
    """Cache only frozen inputs. The temporary model view points at the training VAE."""
    import torch
    from diffusers import QwenImage21Pipeline
    from t2i_mask_render import encode_text

    meta, raw, ids = references(panel)
    require(digest(panel / "manifest.json") == expected_manifest, "Changed validation panel")
    with torch.inference_mode():
        pipe = QwenImage21Pipeline.from_pretrained(
            str(model), transformer=None, torch_dtype=torch.bfloat16, local_files_only=True
        )
        prompts, _ = encode_text(pipe, meta["groups"], False)
        pipe.vae.requires_grad_(False).cuda().eval()
        return {
            k: (prompts[k].cpu(), [tuple(v.cpu() for v in fixed_input(pipe, raw[i], i)) for i in indices])
            for k, indices in ids.items()
        }


def validate(net, cache):
    """Evaluate the active adapter without advancing the training RNG or making gradients."""
    import torch

    training = net.training
    device = next(net.parameters()).device
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            net.eval()
            values = {
                k: torch.stack([velocity_error(net, emb, b).mean() for b in draws]).mean().item()
                for k, (emb, draws) in cache.items()
            }
    finally:
        net.train(training)
    require(values and np.isfinite(list(values.values())).all(), "Non-finite or empty validation")
    return values


def summary(losses, ids):
    require(losses.keys() == ids.keys() and losses, "Incomplete validation coverage")
    images = sum(len(v) for v in ids.values())
    loss = sum(losses[k] * len(v) for k, v in ids.items()) / images
    return dict(
        val_loss=loss,
        macro_val_loss=mean(losses.values()),
        images=images,
        draws=images * len(TIMES),
        **losses,
    )
