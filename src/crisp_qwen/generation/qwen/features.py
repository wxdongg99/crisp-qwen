"""Encode each distinct edit. Optionally align clean VAE features across runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image
from safetensors import safe_open

from crisp_qwen.generation.qwen.compat import pack_latents
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, locked
from crisp_qwen.core.tensors import save_features
from crisp_qwen.generation.qwen.continuation import frozen_prefix, splice
from crisp_qwen.generation.qwen.views import validate_manifest
from crisp_qwen.core.images import mark
from crisp_qwen.generation.qwen.prompt_graph import GuideEncoder
from crisp_qwen.core.geometry import GRID, GUIDE_SLOTS, LATENT_CHANNELS, SIZE
from crisp_qwen.data.zju.cohort_ids import TRAIN, VALIDATION
from crisp_qwen.generation.qwen.vae import add_vae, default_model, pipeline, resolve_vae


def align_clean(root, config, raw, masks, bank, model, vae):
    """Match only unchanged images by key, never by row number or mask alone."""
    src = root / "inputs"
    previous = read(src / "views.json")
    validate_manifest(previous)
    require(previous["source_sha256"] == config["source_sha256"], "Different source manifest")
    arrays = src / "views.npz"
    require(previous["arrays_sha256"] == digest(arrays), "Clean source changed")
    file = root / "features.safetensors"
    source_sha = digest(file)
    require(read(root / "audit-runs.json")["cache_sha256"] == source_sha, "Unaudited reference cache")
    indices = {
        (r["key"], r["split"], r["caption"]): i for i, r in enumerate(previous["rows"]) if r["view"] == 0
    }
    matched = 0
    with np.load(arrays) as archive, safe_open(file, framework="pt") as cache:
        meta = cache.metadata()
        vae.check_cache(meta)
        require(
            meta["views_sha"] == digest(src / "views.json")
            and meta["model"] == model
            and "prompt" not in meta,
            "Wrong clean reference",
        )
        old, old_masks = archive["target"], archive["mask"]
        saved = {key: cache.get_tensor(key) for key in ("target", "condition")}
        for key, features in saved.items():
            require(
                features.shape == (len(previous["rows"]), *bank[key].shape[1:])
                and features.dtype == bank[key].dtype,
                "Incompatible clean feature layout",
            )
        for j, row in enumerate(config["rows"]):
            if row["view"] != 0:
                continue
            i = indices[(row["key"], row["split"], row["caption"])]
            require(
                np.array_equal(old[i], raw[j]) and np.array_equal(old_masks[i], masks[j]),
                "Clean pixel mismatch",
            )
            # Sampling order affects targets. BF16 kernels may also vary with the last batch size.
            for key, features in saved.items():
                bank[key][j].copy_(features[i])
            matched += 1
    require(matched == TRAIN + VALIDATION, "Invalid clean subset")
    return source_sha


@torch.no_grad()
def build(args):
    path = args.output
    with locked(path.with_name(path.name + ".lock")):
        return _build(args)


def _build(args):
    torch.manual_seed(23)
    src = args.inputs
    config = json.loads((src / "views.json").read_text())
    rows = config["rows"]
    validate_manifest(config)
    if "unit" in config:
        require(
            not args.extend_from and not args.clean_reference,
            "ZJU continuation options do not apply to single defect caches",
        )
    if digest(src / "views.npz") != config["arrays_sha256"]:
        raise ValueError("Views changed")
    if args.output.exists():
        raise FileExistsError(args.output)
    vae = resolve_vae(args.model, args.vae)
    first, last = 0, len(rows)
    extra = {}
    if args.extend_from:
        require(not args.clean_reference, "Continuation already includes the original validation rows")
        first, keep, parent = frozen_prefix(args.extend_from, config, str(args.model), vae)
        last -= VALIDATION
        extra["parent"] = json.dumps(parent, sort_keys=True)
    p = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16, transformer=None)
    text_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    p.text_encoder.to(text_device).requires_grad_(False).eval()
    p.vae.to("cuda:0").eval()
    mean = torch.tensor(p.vae.config.latents_mean, device="cuda:0").view(1, LATENT_CHANNELS, 1, 1, 1)
    inv = 1 / torch.tensor(p.vae.config.latents_std, device="cuda:0").view(1, LATENT_CHANNELS, 1, 1, 1)
    with np.load(src / "views.npz") as data:
        x, mask = data["target"], data["mask"]
        coverage = torch.from_numpy(data["coverage"])
    require(len(x) == len(mask) == len(coverage) == len(rows), "Changed training view count")
    patch = SIZE // GRID
    inputs = torch.from_numpy(mask).view(-1, GRID, patch, GRID, patch).any((2, 4)).flatten(1)
    if not (inputs & (coverage > 0)).any(1).all():
        raise ValueError("LFP has lost a defect")
    encode_guide = GuideEncoder(p, text_device, args.prompt_encoder)
    prompts = None
    pad = None
    targets = []
    refs = []

    def encode(ims, sample):
        arr = torch.from_numpy(np.stack([np.asarray(im) for im in ims]))
        tensor = (
            (arr.float() / 127.5 - 1)
            .permute(0, 3, 1, 2)
            .unsqueeze(2)
            .contiguous()
            .to("cuda:0", torch.bfloat16)
        )
        d = p.vae.encode(tensor).latent_dist
        z = d.sample() if sample else d.mode()
        return pack_latents(p, ((z - mean) * inv).bfloat16()).cpu()

    if first:
        # Advance the posterior sampler in the same four-image batches as the original cache.
        # Verify the last old batch to catch incompatible RNG streams or VAE configurations.
        for _ in range(0, first - 4, 4):
            torch.randn((4, LATENT_CHANNELS, 1, GRID, GRID), device="cuda:0", dtype=torch.bfloat16)
        anchor = encode([Image.fromarray(im).convert("RGBA") for im in x[first - 4 : first]], True)
        require(
            torch.equal(anchor, keep["target"][-VALIDATION - 4 : -VALIDATION]), "VAE prefix replay failed"
        )
    for j in range(first, last, 4):
        imgs = [Image.fromarray(im) for im in x[j : j + 4]]
        guides = [mark(img, m) for img, m in zip(imgs, mask[j : j + 4])]
        targets.append(encode([im.convert("RGBA") for im in imgs], True))
        refs.append(encode([im.convert("RGBA") for im in guides], False))
        for i, (r, guide) in enumerate(zip(rows[j : j + 4], guides, strict=True), j):
            e, b = encode_guide(r["caption"], guide)
            if prompts is None:
                pad = b
                # Long prompts dominate host memory. Write directly into the final tensor.
                prompts = e.new_empty((last - first, *e.shape[1:]))
            require(torch.equal(b, pad), "This experiment requires identical image slot layouts")
            require(
                e.shape == prompts[:1].shape and e.dtype == prompts.dtype, "Changed prompt shape or dtype"
            )
            prompts[i - first].copy_(e[0])
        if j % 48 == 0:
            print("encoded", min(j + 4, last) - first, "/", last - first, flush=True)
    bank = dict(
        target=torch.cat(targets),
        condition=torch.cat(refs),
        prompt=prompts,
        mask=coverage[first:last],
        img_mask=torch.cat([pad, pad.new_ones((1, GUIDE_SLOTS))], 1),
    )
    if first:
        splice(bank, keep, first, last)
    if args.clean_reference:
        extra["clean_reference_sha"] = align_clean(
            args.clean_reference, config, x, mask, bank, str(args.model), vae
        )
    save_features(
        args.output,
        bank,
        dict(
            views_sha=digest(src / "views.json"),
            model=str(args.model),
            vae=json.dumps(vae.identity, sort_keys=True),
            **extra,
        ),
    )
    print("cache", digest(args.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=default_model())
    p.add_argument(
        "--extend-from", type=Path, help="Audited original bank root for a longer crisp-v2 run"
    )
    p.add_argument(
        "--clean-reference",
        type=Path,
        help="Audited training root for matching clean VAE targets and conditions in paired ablations",
    )
    p.add_argument(
        "--prompt-encoder",
        choices=("auto", "graph", "eager"),
        default="auto",
        help="Use the fixed-layout CUDA graph, or eager Diffusers as a reference.",
    )
    build(p.parse_args())
