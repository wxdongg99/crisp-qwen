"""Audit spatial contributions to unweighted T2I velocity MSE at fixed noise levels."""

import argparse
from pathlib import Path

import numpy as np

from dataset_spec import component
from train_t2i_mask import WEIGHTS
from t2i_mask_render import condition
from zju_common import atomic_json, digest, hash_bytes, read, require, staged_dir, write_csv
from zju_vae import add_vae, default_model, pipeline, resolve_vae

# Indices into the 1000-entry unshifted training scheduler, not inference timesteps.
TIMES = (125, 375, 625, 875)


def fractions(error, area):
    """Per-example averages, so that area * fg + (1 - area) * bg reconstructs full MSE."""
    require(error.shape == area.shape and error.ndim == 2, "Expected one weight per latent position")
    fg = (error * area).sum(1)
    bg = (error * (1 - area)).sum(1)
    n = area.sum(1)
    length = error.shape[1]
    require((n > 0).all() and (n < length).all(), "Empty foreground or background")
    return n / length, fg / n, bg / (length - n)


def errors(pipe, emb, mask, index):
    import torch
    from qwen_compat import pack_latents, unpack_latents

    x = torch.from_numpy(mask).cuda().view(1, 1, 256, 256).float()
    rgba = (
        torch.cat([x.expand(-1, 3, -1, -1), torch.ones_like(x)], 1).mul(2).sub(1).bfloat16().unsqueeze(2)
    )
    config = pipe.vae.config

    def channels(values):
        return torch.tensor(values, device="cuda").view(1, config.z_dim, 1, 1, 1)

    def rng(seed):
        return torch.Generator(device="cuda").manual_seed(seed + index)

    z = pipe.vae.encode(rgba).latent_dist.sample(generator=rng(150000))
    z = (z - channels(config.latents_mean)) * (1.0 / channels(config.latents_std))
    z = z.bfloat16().expand(len(TIMES), -1, -1, -1, -1)
    noise = torch.randn(z.shape, dtype=z.dtype, device="cuda", generator=rng(600000))
    times = pipe.scheduler.timesteps[list(TIMES)].cuda()
    sigma = pipe.scheduler.sigmas[list(TIMES)].to("cuda", z.dtype)[:, None, None, None, None]
    tokens = pack_latents(pipe, (1.0 - sigma) * z + sigma * noise)
    h, w = z.shape[-2:]
    slots = h * w // 4
    pads = torch.zeros((len(TIMES), emb.shape[1] + slots), device="cuda", dtype=torch.bool)
    pads[:, -slots:] = True
    with torch.autocast(device_type="cuda", dtype=z.dtype):
        pred = pipe.transformer(
            hidden_states=tokens,
            encoder_hidden_states=emb.repeat(len(TIMES), 1, 1),
            encoder_hidden_states_mask=None,
            timestep=times / 1000,
            img_shapes=[[(1, h, w)]] * len(TIMES),
            img_mask=pads,
            return_dict=False,
        )[0]
    pred = unpack_latents(pipe, pred[:, -tokens.shape[1] :])
    require(pred.shape == z.shape, "Wrong velocity layout")
    e = (pred.float() - (noise - z).float()).square().mean((1, 2)).flatten(1).double()
    ratio = torch.nn.functional.avg_pool2d(x, 16).flatten(1).expand_as(e).double()
    result = {"sigma": sigma.flatten().tolist(), "loss": e.mean(1).tolist()}
    for prefix, area in (("soft", ratio), ("hit", (ratio > 0).double())):
        for key, values in zip(("area", "fg", "bg"), fractions(e, area)):
            result[f"{prefix}_{key}"] = values.tolist()
    return result


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    manifest = args.panel / "manifest.json"
    meta = read(manifest)
    raw = np.load(args.panel / "reference.npy", allow_pickle=False)
    require(
        meta["reference"] == digest(args.panel / "reference.npy")
        and raw.shape == (len(meta["rows"]), 256, 256)
        and all(hash_bytes(v) == r["pixels"] for v, r in zip(raw, meta["rows"])),
        "Expected intact 256px references",
    )
    groups = meta["groups"]
    for key in groups:
        category, defect = key.split("/")
        component(category)
        component(defect)
    root = args.lora_root or args.lora
    ids = list(groups) if args.lora_root else ["shared"]
    weights = {k: digest((root / k if args.lora_root else root) / WEIGHTS) for k in ids}
    if args.lora_root or (root / "routes.json").exists():
        require(
            read(root / "routes.json") == dict(manifest=digest(manifest), weights=weights),
            "Mismatched adapter or panel",
        )
    rows = []
    with staged_dir(args.out) as out, torch.inference_mode():
        pipe = pipeline(
            QwenImage21Pipeline, args.model, resolve_vae(args.model, args.vae), torch.bfloat16
        )
        require(len(pipe.scheduler.timesteps) == 1000, "Unexpected scheduler")
        prompts, _ = condition(pipe, groups, False)
        if args.lora:
            pipe.load_lora_weights(str(root), local_files_only=True)
        for j, (label, group) in enumerate(groups.items()):
            if args.lora_root:
                name = f"branch{j}"
                pipe.load_lora_weights(str(root / label), adapter_name=name, local_files_only=True)
                pipe.set_adapters(name)
                require(pipe.get_active_adapters() == [name], "Incorrect branch")
            for idx in group["evaluation"]:
                info = meta["rows"][idx]
                require(info["role"] == "evaluation" and info["group"] == label, "Unexpected reference")
                entries = errors(pipe, prompts[label], raw[idx], idx)
                for n, t in enumerate(TIMES):
                    rows.append(
                        dict(
                            group=label,
                            index=idx,
                            image=info["image"],
                            time_index=t,
                            **{key: values[n] for key, values in entries.items()},
                        )
                    )
        require(
            len(rows) == len(TIMES) * sum(r["role"] == "evaluation" for r in meta["rows"])
            and len({(r["index"], r["time_index"]) for r in rows}) == len(rows)
            and np.isfinite([r["loss"] for r in rows]).all(),
            "Invalid evaluation coverage",
        )
        write_csv(out / "velocity.csv", rows)
        atomic_json(
            out / "receipt.json",
            dict(
                weights=weights,
                reference=meta["reference"],
                manifest=digest(manifest),
                samples=len(rows),
                sha=digest(out / "velocity.csv"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--panel", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    for flag in ("lora", "lora-root"):
        source.add_argument("--" + flag, type=Path)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
