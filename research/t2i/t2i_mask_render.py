"""Generate candidate binary masks from text only. Never replace rejected samples."""

import argparse
import gc
import math
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.data.spec import component
from research.t2i.t2i_routes import MaskAdapters
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.generation.qwen.vae import add_vae, default_model, pipeline, resolve_vae


DEFAULT_THRESHOLD = 0.9


def mask_threshold(value):
    require(type(value) in (int, float) and 0 < value < 1, "Mask threshold must lie in (0,1)")
    return float(value)


def binarize(image, threshold=DEFAULT_THRESHOLD):
    """Strict comparison with channel-mean intensity. Old runs use CRISP's 0.8 on [-1,1]."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint16)
    return pixels.sum(2, dtype=np.uint16) > mask_threshold(threshold) * 765


def valid(mask, min_mask_area=1):
    h, w = mask.shape
    return bool(
        mask.sum() >= min_mask_area
        and not mask.all()
        and max(mask[0].sum(), mask[-1].sum()) <= w / 3
        and max(mask[:, 0].sum(), mask[:, -1].sum()) <= h / 3
    )


def encode_text(pipe, groups, negative):
    """Keep the frozen text encoder and denoiser on the GPU at different times."""
    import torch

    pipe.text_encoder.requires_grad_(False).cuda().eval()

    def encode(prompt):
        v, pad, image_slots = pipe.encode_prompt(prompt=prompt, device="cuda")
        require(pad is None and not image_slots.any().item(), "Expected an unpadded text-only condition")
        return v

    states = {key: encode(group["prompt"]) for key, group in groups.items()}
    empty = encode("") if negative else None
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    return states, empty


def condition(pipe, groups, negative):
    states, empty = encode_text(pipe, groups, negative)
    pipe.transformer.cuda().eval()
    pipe.vae.cuda().eval()
    return states, empty


def generate(pipe, states, empty, stage, args, groups, *, adapters=None):
    import torch

    rows = []
    for key in groups:
        category, defect = map(component, key.split("/"))
        if adapters is not None:
            adapters.activate(pipe, key)
        raw = stage / "raw" / category / defect
        masks = stage / "mask" / category / defect
        for folder in [raw, masks]:
            folder.mkdir(parents=True)
        passed = 0
        for start in range(0, args.count, args.batch):
            ids = list(range(start, min(start + args.batch, args.count)))
            generators = [torch.Generator(device="cuda").manual_seed(args.seed + i) for i in ids]
            # There is no image input, not even an empty guide or a shape template.
            images = pipe(
                prompt_embeds=states[key].repeat(len(ids), 1, 1),
                negative_prompt_embeds=empty.repeat(len(ids), 1, 1) if empty is not None else None,
                true_cfg_scale=args.cfg,
                num_inference_steps=args.steps,
                output_resolution=args.size,
                height=args.size,
                width=args.size,
                generator=generators,
            ).images
            require(len(images) == len(ids), "Incomplete batch")
            for i, image in zip(ids, images):
                require(image.size == (args.size, args.size), "Unexpected size")
                name = f"{i:04d}.png"
                image.save(raw / name)
                mask = binarize(image, getattr(args, "mask_threshold", DEFAULT_THRESHOLD))
                Image.fromarray(mask.astype("uint8") * 255).save(masks / name)
                good = valid(mask, min_mask_area=getattr(args, "min_mask_area", 1))
                passed += good
                rows.append(
                    dict(
                        group=key,
                        index=i,
                        seed=args.seed + i,
                        raw_sha=digest(raw / name),
                        mask_sha=digest(masks / name),
                        pixels=hash_bytes(mask),
                        area=int(mask.sum()),
                        valid=good,
                    )
                )
            print(key, start + len(ids), "/", args.count, "valid", passed, flush=True)
    return rows


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    require(
        args.size > 0
        and args.size % 32 == 0
        and min(args.steps, args.batch, args.count) > 0
        and 1 <= args.min_mask_area < args.size**2
        and math.isfinite(args.cfg)
        and args.cfg >= 1,
        "Invalid generation settings",
    )
    threshold = mask_threshold(getattr(args, "mask_threshold", DEFAULT_THRESHOLD))
    meta = read(args.manifest)
    groups = meta["groups"]
    if args.labels:
        require(
            len(set(args.labels)) == len(args.labels) and set(args.labels) <= set(groups),
            "Unknown or duplicate group",
        )
        groups = {k: groups[k] for k in args.labels}
    require(groups, "Missing prompts")
    require(args.size == meta["dataset"]["size"], "Use the training resolution")
    adapters = MaskAdapters(args, args.manifest, groups)
    vae = resolve_vae(args.model, args.vae)
    with staged_dir(args.out) as stage, torch.inference_mode():
        pipe = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        if args.vae_slicing:
            pipe.vae.enable_slicing()
        states, empty = condition(pipe, groups, args.cfg > 1)
        weight = adapters.weight
        rows = generate(pipe, states, empty, stage, args, groups, adapters=adapters)
        atomic_json(
            stage / "result.json",
            dict(
                manifest=digest(args.manifest),
                groups=list(groups),
                vae=vae.identity,
                weight=weight,
                policy=adapters.policy,
                size=args.size,
                steps=args.steps,
                cfg=args.cfg,
                count=args.count,
                min_mask_area=args.min_mask_area,
                mask_threshold=threshold,
                seed=args.seed,
                batch=args.batch,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                rows=rows,
            ),
        )
        print("finished", len(rows), weight, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    source = p.add_mutually_exclusive_group()
    source.add_argument("--base", action="store_true", help="Explicit untrained base-model control")
    source.add_argument(
        "--lora-root", type=Path, help="Independent adapters with a routes.json weight index"
    )
    source.add_argument(
        "--lora",
        type=Path,
        help="Export directory (default: verified EMA 50N in lora/ beside the input panel).",
    )
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument(
        "--min-mask-area",
        "--min-mask-pixels",
        type=int,
        default=1,
        help="Reject masks below this number of foreground pixels without resampling",
    )
    p.add_argument(
        "--mask-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Keep pixels whose RGB mean / 255 exceeds this value. Use 0.5 for the half-intensity experiment.",
    )
    p.add_argument("--count", type=int, default=16)
    p.add_argument(
        "--vae-slicing", action="store_true", help="Decode each image separately to limit VAE peak memory"
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=17001)
    p.add_argument("--cfg", type=float, default=1.0)
    run(p.parse_args())
