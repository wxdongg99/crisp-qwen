"""Reproduce an isolated reference operation. Source images are never altered."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.generation.qwen.vae import add_vae, default_model, pipeline, resolve_vae


def rgb(path):
    with Image.open(path) as f:
        require(f.size == (256, 256), f"Expected 256 px RGB: {path}")
        return np.array(f.convert("RGB"))


def region(path):
    with Image.open(path) as f:
        require(f.size == (256, 256), "Mask must be aligned")
        x = np.asarray(f)
    require(x.ndim == 2 and set(np.unique(x).tolist()) in ({0, 1}, {0, 255}), "Expected binary mark")
    return x > 0


def reference(args):
    import torch

    vae = resolve_vae(args.model, args.vae)
    model = vae.load(torch.bfloat16).cuda()
    x = torch.tensor(rgb(args.base), device="cuda").float() / 127.5 - 1
    rgba = torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)
    x = rgba.permute(2, 0, 1).contiguous()[None, :, None].to(model.dtype)
    with torch.inference_mode():
        mu = x.new_tensor(model.config.latents_mean).view(1, -1, 1, 1, 1)
        sd = x.new_tensor(model.config.latents_std).view_as(mu)
        z = (model.encode(x).latent_dist.mode() - mu) / sd
        y = model.decode(z * sd + mu, return_dict=False)[0][0, :3, 0]
    image = ((y.float() * 0.5 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return image, dict(base=digest(args.base), vae=vae.identity, posterior="mode")


def compensate(args):
    from research.m2m.texture import correct

    rec = read(args.reference / "record.json")
    path = args.reference / "image.png"
    require(rec["action"] == "reference" and rec["base"] == digest(args.base), "Other background")
    require(rec["output"] == digest(path), "Changed VAE reconstruction")
    y, gains = correct(rgb(args.image), rgb(args.base), region(args.mask), rgb(path), args.policy)
    return y, dict(
        source=digest(args.image),
        base=rec["base"],
        reference=digest(args.reference / "record.json"),
        mask=digest(args.mask),
        gains=gains.tolist(),
        policy=args.policy,
    )


def normal(args):
    from research.m2m.lattice import correct_normal

    y, info = correct_normal(rgb(args.image), policy=args.policy)
    return y, dict(source=digest(args.image), policy=args.policy, **info)


def text(args):
    """Single-image check using public Diffusers APIs and the exported RGB adapter."""
    import torch
    from diffusers import QwenImage21Pipeline

    require(args.prompt.strip() and args.steps > 0, "Empty text or invalid step count")
    vae = resolve_vae(args.model, args.vae)
    pipe = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16)
    with torch.inference_mode():
        pipe.text_encoder.cuda()
        v, pad, slots = pipe.encode_prompt(prompt=args.prompt, device="cuda")
        require(pad is None and not slots.any().item(), "Unexpected image condition")
        pipe.text_encoder.cpu()
        pipe.text_encoder = None
        torch.cuda.empty_cache()
        pipe.load_lora_weights(
            str(args.weights.parent), weight_name=args.weights.name, local_files_only=True
        )
        pipe.transformer.cuda()
        pipe.vae.cuda()
        result = pipe(
            prompt_embeds=v,
            true_cfg_scale=1.0,
            num_inference_steps=args.steps,
            output_resolution=256,
            height=256,
            width=256,
            generator=torch.Generator("cuda").manual_seed(args.seed),
        )
    return np.array(result.images[0].convert("RGB")), dict(
        prompt=args.prompt,
        weight=digest(args.weights),
        seed=args.seed,
        steps=args.steps,
        vae=vae.identity,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, fn in (
        ("text", text),
        ("normal", normal),
        ("reference", reference),
        ("compensate", compensate),
    ):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out", type=Path, required=True, help="New output directory")
        if name in ("text", "reference"):
            p.add_argument("--model", default=default_model())
            add_vae(p)
        if name in ("reference", "compensate"):
            p.add_argument("--base", type=Path, required=True)
        if name in ("normal", "compensate"):
            p.add_argument("--image", type=Path, required=True)
        if name == "normal":
            p.add_argument(
                "--policy",
                choices=("adaptive", "local", "value", "first", "global", "misaligned"),
                default="adaptive",
                help="For blank product backgrounds only. Never apply after inserting a defect.",
            )
        if name == "compensate":
            p.add_argument("--mask", type=Path, required=True)
            p.add_argument("--reference", type=Path, required=True)
            p.add_argument(
                "--policy",
                choices=("unit", "scalar", "multiscale", "ordinary", "shifted"),
                default="unit",
            )
        if name == "text":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--prompt", required=True)
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--steps", type=int, default=40)
    args = parser.parse_args(argv)
    with staged_dir(args.out) as dest:
        image, info = args.fn(args)
        require(image.dtype == np.uint8 and image.shape == (256, 256, 3), "Unexpected output")
        path = dest / "image.png"
        Image.fromarray(image).save(path)
        atomic_json(dest / "record.json", dict(action=args.action, output=digest(path), **info))


if __name__ == "__main__":
    main()
