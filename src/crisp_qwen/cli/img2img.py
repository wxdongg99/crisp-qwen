#!/usr/bin/env python3
"""Official Qwen-Image-2.1 image-editing pipeline wrapper.

The generation call follows the official README image-editing example:
QwenImage21Pipeline(prompt=..., image=..., num_inference_steps=...).
No model internals are modified here.
"""

import argparse
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from diffusers.utils import load_image

from crisp_qwen.core.io import default_path
from crisp_qwen.generation.qwen.vae import add_vae, default_model, pipeline, resolve_vae


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument(
        "--model",
        default=default_model(),
        help="Local model directory or locally cached model ID.",
    )
    p.add_argument("--image", required=True, help="Input image for editing.")
    p.add_argument("--prompt", required=True, help="Editing instruction.")
    p.add_argument("--negative-prompt", default=None)
    p.add_argument("--output", default=default_path("outputs/edit.png"))
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--true-cfg-scale", type=float, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"]
    )
    p.add_argument(
        "--output-resolution",
        type=int,
        default=1024,
        help="Qwen-Image-2.1 image-editing output resolution.",
    )
    p.add_argument("--cpu-offload", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    vae = resolve_vae(args.model, args.vae)
    pipe = pipeline(QwenImage21Pipeline, args.model, vae, dtype)
    if args.device == "cpu":
        pipe.to("cpu")
    elif args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    image = load_image(args.image).convert("RGBA")
    kwargs = {
        "prompt": args.prompt,
        "image": image,
        "num_inference_steps": args.steps,
        "generator": torch.Generator(args.device).manual_seed(args.seed),
        "output_resolution": args.output_resolution,
    }
    if args.negative_prompt is not None or (args.true_cfg_scale or 1.0) > 1.0:
        kwargs["negative_prompt"] = args.negative_prompt or ""
    if args.true_cfg_scale is not None:
        kwargs["true_cfg_scale"] = args.true_cfg_scale
    if args.height is not None:
        kwargs["height"] = args.height
    if args.width is not None:
        kwargs["width"] = args.width

    out = pipe(**kwargs).images[0]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
