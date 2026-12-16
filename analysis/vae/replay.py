"""Decode precisely the same final DiT latents twice. No changes to the installed pipeline."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from analysis.vae.metrics import measure
from diffusers import AutoencoderKLQwenImage21
from PIL import Image
from safetensors.torch import save_file

import render_zju_tail
import zju_render
from zju_common import digest, read, require, write_csv
from zju_regional import decode


@torch.no_grad()
def compare(a):
    dest = a.root / "replay"
    reference = a.patterns / "preview2k"
    cfg = "cfg-3-3"
    fixed = (
        AutoencoderKLQwenImage21.from_pretrained(
            str(a.fix), torch_dtype=torch.bfloat16, local_files_only=True
        )
        .requires_grad_(False)
        .eval()
        .cuda()
    )
    residuals, original = [], []

    def both(pipe, z):
        # Only the final VAE call changes. Use the stock Qwen latent normalization verbatim.
        require(
            tuple(fixed.config.latents_mean) == tuple(pipe.vae.config.latents_mean)
            and tuple(fixed.config.latents_std) == tuple(pipe.vae.config.latents_std),
            "Different latent scales",
        )
        proxy = SimpleNamespace(
            vae=fixed,
            _unpack_latents=pipe._unpack_latents,
            vae_scale_factor=pipe.vae_scale_factor,
            image_processor=pipe.image_processor,
        )
        original.extend(z.detach().cpu().clone().unbind())
        residuals.extend(decode(proxy, z))
        return decode(pipe, z)

    with patch.object(zju_render, "decode", both):
        render_zju_tail.run(
            SimpleNamespace(
                vae="original",
                model="models/Qwen-Image-2.1",
                tokens=None,
                checkpoint=None,
                limit=None,
                scales=None,
                negative="",
                pattern_root=a.patterns / "inference",
                pattern_step=2000,
                bank=a.patterns / "bank.npz",
                data=a.mixed / "data",
                cfg=[(3.0, 3.0)],
                full=False,
                steps=40,
                batch=4,
                shard=0,
                shards=1,
                dest=dest,
                resume=False,
                protocol=None,
            )
        )
    launch = read(dest / "launch.json")
    require(
        launch["vae"]["kind"] == "original"
        and all(launch[k] == v for k, v in read(reference / "launch.json").items()),
        "Protocol changed",
    )
    rows = [json.loads(line) for line in (dest / "records.jsonl").read_text().splitlines()]
    require(len(rows) == len(residuals) == len(original) == 32, "Incomplete latent capture")
    out = a.root / "fixed" / cfg
    out.mkdir(parents=True)
    results = []
    for row, other in zip(rows, residuals, strict=True):
        key = row["key"]
        require(row["sha256"] == digest(reference / cfg / (key + ".png")), f"Stock PNG differs: {key}")
        other.save(out / (key + ".png"))
        d = a.mixed / "data/pairs" / key
        rgb = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=float).mean(2)
        base = rgb(d / "base.png")
        mask = np.asarray(Image.open(d / "mask.png").convert("L")) > 0
        for name, gray in [
            ("stock", rgb(dest / cfg / (key + ".png"))),
            ("fix", rgb(out / (key + ".png"))),
        ]:
            diff = np.abs(gray - base)
            results.append(
                dict(
                    model=name,
                    key=key,
                    inside=float(diff[mask].mean()),
                    outside=float(diff[~mask].mean()),
                    **measure(base, gray),
                )
            )
    save_file(
        {row["key"]: z.contiguous() for row, z in zip(rows, original)},
        str(a.root / "final-latents.safetensors"),
    )
    write_csv(a.root / "same-latent.csv", results)
    print("matched original images", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "patterns", "mixed", "fix"):
        p.add_argument("--" + name, required=True, type=Path)
    compare(p.parse_args())
