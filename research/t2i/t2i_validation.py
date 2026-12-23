"""Fixed, held-out flow targets shared by online monitoring and offline mask evaluation."""

from collections import defaultdict
from contextlib import contextmanager
from statistics import mean

import numpy as np

from crisp_qwen.data.spec import component
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require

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


def reference_latent(pipe, mask, index):
    """Same image-specific posterior for archived validation and spatial diagnostics."""
    import torch

    x = torch.from_numpy(mask).cuda().view(1, 1, 256, 256).float()
    rgba = (
        torch.cat([x.expand(-1, 3, -1, -1), torch.ones_like(x)], 1).mul(2).sub(1).bfloat16().unsqueeze(2)
    )
    config = pipe.vae.config

    def channels(values):
        return torch.tensor(values, device="cuda").view(1, config.z_dim, 1, 1, 1)

    rng = torch.Generator(device="cuda").manual_seed(POSTERIOR_SEED + index)
    z = pipe.vae.encode(rgba).latent_dist.sample(generator=rng)
    return ((z - channels(config.latents_mean)) * (1.0 / channels(config.latents_std))).bfloat16()


def fixed_input(pipe, mask, index, *, noise_seed=NOISE_SEED, schedule_indices=TIMES):
    """Encode once with dedicated generators. Four paired noisy inputs per reference."""
    import torch
    from crisp_qwen.generation.qwen.compat import pack_latents

    require(len(pipe.scheduler.timesteps) == 1000, "Unexpected flow scheduler")
    rng = torch.Generator(device="cuda").manual_seed(noise_seed + index)
    z = reference_latent(pipe, mask, index)
    require(
        len(schedule_indices) == len(TIMES) and all(0 <= i < 1000 for i in schedule_indices),
        "Invalid validation schedule",
    )
    z = z.expand(len(TIMES), -1, -1, -1, -1)
    noise = torch.randn(z.shape, dtype=z.dtype, device="cuda", generator=rng)
    times = pipe.scheduler.timesteps[list(schedule_indices)].cuda()
    sigma = pipe.scheduler.sigmas[list(schedule_indices)].to("cuda", z.dtype)[:, None, None, None, None]
    tokens = pack_latents(pipe, (1.0 - sigma) * z + sigma * noise)
    return tokens, noise - z, times / 1000, sigma.flatten()


def predict(net, prompt, tokens, times):
    """Predict unpatched velocity tokens, with no image condition."""
    import torch

    n, positions, _ = tokens.shape
    h = w = int(positions**0.5)
    require(h * w == positions, "Expected a square mask")
    slots = h * w // 4
    pads = torch.zeros((n, prompt.shape[1] + slots), device=tokens.device, dtype=torch.bool)
    pads[:, -slots:] = True
    with torch.autocast(device_type=tokens.device.type, dtype=tokens.dtype, enabled=tokens.is_cuda):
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
    return pred


def velocity_error(net, prompt, batch):
    """One MSE per (noise level, spatial position)."""
    tokens, target, times, _ = batch
    pred = predict(net, prompt, tokens, times).transpose(1, 2).reshape_as(target)
    return (pred.float() - target.float()).square().mean((1, 2)).flatten(1).double()


def build_banks(panel, model, expected_manifest, *, validation, alignment, arm):
    """Cache only frozen inputs. The temporary model view points at the training VAE."""
    import torch
    from diffusers import QwenImage21Pipeline
    from research.t2i.t2i_mask_render import encode_text

    if validation:
        meta, raw, ids = references(panel)
    else:
        # Alignment-only runs never need reference.npy or a validation prediction.
        meta = read(panel / "manifest.json")
    require(digest(panel / "manifest.json") == expected_manifest, "Changed validation panel")
    with torch.inference_mode():
        pipe = QwenImage21Pipeline.from_pretrained(
            str(model), transformer=None, torch_dtype=torch.bfloat16, local_files_only=True
        )
        prompts, _ = encode_text(pipe, meta["groups"], False)
        pipe.vae.requires_grad_(False).cuda().eval()
        banks = {}
        if validation:
            banks["validation"] = {
                k: (
                    prompts[k].cpu(),
                    [tuple(v.cpu() for v in fixed_input(pipe, raw[i], i)) for i in indices],
                )
                for k, indices in ids.items()
            }
        if alignment:
            banks["alignment"] = support_inputs(panel, meta, arm, pipe, prompts)
        return banks


def build_cache(panel, model, expected_manifest):
    return build_banks(panel, model, expected_manifest, validation=True, alignment=False, arm="repeat")[
        "validation"
    ]


def on_device(cache, keys, device="cuda"):
    return {
        k: (cache[k][0].to(device), [tuple(t.to(device) for t in batch) for batch in cache[k][1]])
        for k in keys
    }


@contextmanager
def evaluating(net):
    """Evaluate the active adapter without advancing the training RNG or making gradients."""
    import torch

    training = net.training
    device = next(net.parameters()).device
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            net.eval()
            yield
    finally:
        net.train(training)


def validate(net, cache):
    import torch

    with evaluating(net):
        values = {
            k: torch.stack([velocity_error(net, emb, b).mean() for b in draws]).mean().item()
            for k, (emb, draws) in cache.items()
        }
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


def support_inputs(panel, meta, arm, pipe, prompts):
    """One original mask per training source, even when the dataset repeats or augments it."""
    import numpy as np
    import torch
    from PIL import Image
    from crisp_qwen.data.spec import component
    from crisp_qwen.core.hashing import digest, hash_bytes
    from crisp_qwen.core.io import read

    path = panel / (arm + ".json")
    require(digest(path) == meta["targets"][arm], "Changed training index")
    targets = {}
    for r in read(path)["rows"]:
        if r["pixels"] == meta["rows"][r["source"]]["pixels"]:
            targets.setdefault(r["source"], r)
    cache = {}
    for key, group in meta["groups"].items():
        batches = []
        for idx in group["support"]:
            r = targets[idx]
            original = meta["rows"][idx]
            require(
                original["role"] == "support" and original["group"] == r["group"] == key,
                "Unexpected training source",
            )
            file = panel / arm / component(r["file"])
            require(digest(file) == r["sha"], "Training example changed")
            with Image.open(file) as im:
                mask = np.asarray(im.convert("L")) > 0
            require(
                mask.shape == (256, 256) and hash_bytes(mask) == r["pixels"], "Mismatched support pixels"
            )
            tokens, _, times, sigmas = fixed_input(pipe, mask, idx)
            grid = int(tokens.shape[1] ** 0.5)
            active = (
                torch.from_numpy(mask)
                .reshape(grid, 256 // grid, grid, 256 // grid)
                .any(dim=(1, 3))
                .flatten()
            )
            batches.append((tokens.cpu(), active, times.cpu(), sigmas.cpu()))
        cache[key] = (prompts[key].cpu(), batches)
    return cache
