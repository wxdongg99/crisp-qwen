"""Cache the exact Qwen inputs for the two matched 8k arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from zju_common import digest, save_features
from zju_pairs import mark
from zju_protocol import GRID, GUIDE_SLOTS, LATENT_CHANNELS
from zju_vae import add_vae, default_model, pipeline, resolve_vae


@torch.no_grad()
def build(args):
    torch.manual_seed(23)
    src = args.inputs
    config = json.loads((src / "views.json").read_text())
    rows = config["rows"]
    if digest(src / "views.npz") != config["arrays_sha256"]:
        raise ValueError("Views changed")
    if args.output.exists():
        raise FileExistsError(args.output)
    vae = resolve_vae(args.model, args.vae)
    p = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16, transformer=None)
    text_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    p.text_encoder.to(text_device).requires_grad_(False).eval()
    p.vae.to("cuda:0").eval()
    mean = torch.tensor(p.vae.config.latents_mean, device="cuda:0").view(1, LATENT_CHANNELS, 1, 1, 1)
    inv = 1 / torch.tensor(p.vae.config.latents_std, device="cuda:0").view(1, LATENT_CHANNELS, 1, 1, 1)
    data = np.load(src / "views.npz")
    x, mask = data["target"], data["mask"]
    coverage = torch.from_numpy(data["coverage"])
    inputs = torch.from_numpy(mask).view(-1, 16, 16, 16, 16).sum((2, 4)).flatten(1)
    if not ((inputs * (coverage > 0)).sum(1) > 0).all():
        raise ValueError("LFP has lost a defect")
    prompts = []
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
        return p._pack_latents(((z - mean) * inv).bfloat16(), len(ims), LATENT_CHANNELS, GRID, GRID).cpu()

    for j in range(0, len(rows), 4):
        imgs = [Image.fromarray(im) for im in x[j : j + 4]]
        guides = [mark(img, m).convert("RGBA") for img, m in zip(imgs, mask[j : j + 4])]
        targets.append(encode([im.convert("RGBA") for im in imgs], True))
        refs.append(encode(guides, False))
        for r, guide in zip(rows[j : j + 4], guides):
            e, a, b = p.encode_prompt(r["caption"], image=[guide], device=text_device)
            if a is not None or int(b.sum()) != GUIDE_SLOTS:
                raise ValueError("Unexpected prompt padding or condition size")
            if pad is None:
                pad = b.cpu()
            if not torch.equal(b.cpu(), pad):
                raise ValueError("This experiment requires identical image slot layouts")
            prompts.append(e.cpu())
        if j % 48 == 0:
            print("encoded", j + 4, "/", len(rows), flush=True)
    bank = dict(
        target=torch.cat(targets),
        condition=torch.cat(refs),
        prompt=torch.cat(prompts),
        mask=coverage,
        img_mask=torch.cat([pad, pad.new_ones((1, GUIDE_SLOTS))], 1),
    )
    save_features(
        args.output,
        bank,
        dict(
            views_sha=digest(src / "views.json"),
            model=str(args.model),
            vae=json.dumps(vae.identity, sort_keys=True),
        ),
    )
    print("cache", digest(args.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=default_model())
    build(p.parse_args())
