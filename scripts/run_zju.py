#!/usr/bin/env python3
"""Thin ZJU adapter around the official Qwen-Image-2.1 img2img call.

This intentionally does not own the model implementation. It loads one ZJU
base image plus its mask, builds a prompt, and calls the same
QwenImage21Pipeline used by scripts/qwen_img2img.py.
"""
import argparse
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from diffusers.utils import load_image
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--image", required=True)
    p.add_argument("--mask", default=None)
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", default="outputs/zju_edit.png")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--output-resolution", type=int, default=1024)
    return p.parse_args()


def main():
    args = parse_args()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=dtype).to(args.device)
    image = load_image(args.image).convert("RGBA")
    # Mask is intentionally an external preprocessing artifact. The official
    # pipeline receives the edited image; any mask compositing belongs here.
    if args.mask:
        Image.open(args.mask).convert("L")  # validate mask is readable
    out = pipe(
        prompt=args.prompt,
        image=image,
        num_inference_steps=args.steps,
        generator=torch.Generator("cuda").manual_seed(args.seed),
    ).images[0]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
