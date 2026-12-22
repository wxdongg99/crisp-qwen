"""Paired one-step restoration. Use frozen training/validation masks, not samples from a noise prior."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require, read, atomic_json, staged_dir
from crisp_qwen.generation.qwen.vae import resolve_vae, pipeline, default_model
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_validation import predict, reference_latent, TIMES
from research.t2i.train_t2i_mask import WEIGHTS

SEED = 640000
BANDS = (8, 16, 32)
COLUMNS = (
    "mse",
    "iou",
    "boundary",
    "iou50",
    *(f"{side}{cut}" for cut in BANDS for side in ("low", "high")),
)


def paired(pipe, masks, ids):
    import torch
    from crisp_qwen.generation.qwen.compat import pack_latents

    z = torch.cat([reference_latent(pipe, m, i) for m, i in zip(masks, ids)])
    eps = torch.cat(
        [
            torch.randn(
                v[None].shape,
                device=z.device,
                dtype=z.dtype,
                generator=torch.Generator(device="cuda").manual_seed(SEED + i),
            )
            for v, i in zip(z, ids)
        ]
    )
    t = pipe.scheduler.timesteps[list(TIMES)].to(z.device) / 1000
    sig = pipe.scheduler.sigmas[list(TIMES)].to(z.device)
    require(
        torch.allclose(t, sig) and torch.allclose(t, t.new_tensor([0.875, 0.625, 0.375, 0.125])),
        "Wrong noise order",
    )
    a = sig.to(z.dtype).view(1, 4, 1, 1, 1, 1)
    x = ((1 - a) * z[:, None] + a * eps[:, None]).flatten(0, 1)
    return z, pack_latents(pipe, x), t.repeat(len(z)), (eps - z).repeat_interleave(4, 0)


def decode(vae, z):
    import torch

    def scale(values):
        return torch.tensor(values, device=z.device, dtype=vae.dtype).reshape(1, -1, 1, 1, 1)

    latents = z.to(vae.dtype) * scale(vae.config.latents_std) + scale(vae.config.latents_mean)
    y = vae.decode(latents, return_dict=False)[0][:, :3, 0].float()
    return (y * 0.5 + 0.5).clamp(0, 1).mean(1)


def spatial(pred, truth):
    """Compare 256px soft intensities with the true binary masks. High-pass and low-pass partition SSE."""
    import torch
    import torch.nn.functional as F

    def iou(m):
        return (m & truth).sum((-1, -2)) / (m | truth).sum((-1, -2)).clamp_min(1)

    def dilate(m, r):
        return F.max_pool2d(m.float(), 2 * r + 1, stride=1, padding=r).bool()

    def edge(m):
        return m & dilate(~m, 1)

    def hit(a, b):
        return (a & dilate(b, 2)).sum((-1, -2)) / a.sum((-1, -2)).clamp_min(1)

    b = pred > 0.9
    e, ref = edge(b), edge(truth)
    p, r = hit(e, ref), hit(ref, e)
    values = [iou(b), 2 * p * r / (p + r).clamp_min(1e-10), iou(pred > 0.5)]
    axis = torch.fft.fftfreq(256, d=1 / 256, device=pred.device)
    radius = axis[:, None].square() + axis[None].square()
    error = torch.fft.fft2(pred - truth.float(), norm="ortho").abs().square()
    for cutoff in BANDS:
        for filt in (radius < cutoff**2, radius >= cutoff**2):
            values.append((error * filt).sum((-1, -2)) / truth.sum((-1, -2)).clamp_min(1))
    return torch.stack(values, 1)


def path_for(task, roots, s):
    suffix = (task["group"], str(s)) if task["kind"] == "dense" else (str(s), task["group"])
    return roots[task["kind"]].joinpath(*suffix, WEIGHTS)


def run(args):
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline
    from crisp_qwen.generation.qwen.compat import unpack_latents

    jobs = read(args.inputs / "tasks.json")
    require(0 <= args.slot < args.workers and len(jobs) == 32, "Wrong shard")
    roots = {key: getattr(args, key) for key in ("dense", "sweep", "transfer")}
    tasks = [
        (i, jobs[i])
        for i in range(args.slot, len(jobs), args.workers)
        if (jobs[i]["kind"] != "dense" or not args.coarse_only)
    ]
    require(tasks, "Empty replay shard")
    vae = resolve_vae(args.model)
    pipe = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16, text_encoder=None)
    pipe.vae.requires_grad_(False).cuda().eval()
    net = pipe.transformer.requires_grad_(False).cuda().eval()
    activate(pipe, path_for(tasks[0][1], roots, 100))
    with torch.inference_mode():
        for i, task in tasks:
            dest = args.out / str(i)
            if dest.exists():
                require(
                    read(dest / "full.json")["task"] == task
                    and read(dest / "full.json")["seed"] == SEED
                    and read(dest / "full.json")["vae"] == vae.identity
                    and read(dest / "full.json")["sha"] == digest(dest / "maps.npz"),
                    "Unverifiable partial output",
                )
                continue
            path = args.inputs / task["path"]
            require(digest(path) == task["sha"], "Mask or prompt changed")
            frozen = load_file(str(path))
            truth = frozen["masks"].cuda()
            prompt = frozen["prompt"].cuda()
            require(
                len(task["ids"]) == len(set(task["ids"])) == len(truth) == 6
                and truth.flatten(1).any(1).all(),
                "Wrong panel",
            )
            z, tokens, times, target = paired(pipe, frozen["masks"].numpy(), task["ids"])
            labels = truth.repeat_interleave(4, 0)
            control = decode(pipe.vae, z)
            base_vae = spatial(control, truth)
            rows = []
            examples = []
            steps = sorted({0, *map(int, task["weights"])})
            print("start", i, task["group"], len(steps), flush=True)
            for s in steps:
                if s:
                    f = path_for(task, roots, s)
                    require(digest(f) == task["weights"][str(s)], "Checkpoint changed")
                    copy_adapter(net, load_file(str(f)))
                else:
                    pipe.disable_lora()
                pred = torch.cat(
                    [predict(net, prompt, x, t) for x, t in zip(tokens.split(12), times.split(12))]
                )
                if not s:
                    pipe.enable_lora()
                velocity = unpack_latents(pipe, pred).float()
                loss = (velocity - target.float()).square().flatten(1).mean(1)
                estimate = (
                    unpack_latents(pipe, tokens).float() - times[:, None, None, None, None] * velocity
                )
                decoded = torch.cat([decode(pipe.vae, x) for x in estimate.split(8)])
                metrics = torch.cat((loss[:, None], spatial(decoded, labels)), dim=1).view(6, 4, -1)
                rows.append(metrics.cpu().numpy())
                examples.append((decoded[:4] * 255).round().byte().cpu().numpy())
                if s % 100 == 0:
                    print(i, s, metrics[:3, :, 0].mean().item(), flush=True)
            require(np.isfinite(rows).all() and base_vae.isfinite().all(), "Invalid metrics")
            with staged_dir(dest) as folder:
                np.savez_compressed(
                    folder / "maps.npz",
                    preview=examples,
                    gt=frozen["masks"][0].numpy(),
                    vae=(control[0] * 255).round().byte().cpu().numpy(),
                    metrics=rows,
                    baseline=base_vae.cpu().numpy(),
                )
                atomic_json(
                    folder / "full.json",
                    dict(
                        task=task,
                        seed=SEED,
                        steps=steps,
                        cols=COLUMNS,
                        times=(times[:4] * 1000).round().int().tolist(),
                        sha=digest(folder / "maps.npz"),
                        device=torch.cuda.get_device_name(),
                        vae=vae.identity,
                    ),
                )
            print("done", i, task["group"], torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "sweep", "transfer", "dense", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--coarse-only", action="store_true")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--model", default=default_model())
    run(p.parse_args())
