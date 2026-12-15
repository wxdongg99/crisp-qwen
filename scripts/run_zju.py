#!/usr/bin/env python3
"""Edit one image with Qwen-Image-2.1 using an optional opaque region guide."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from zju_pairs import CLASSES, mark, prompt_for


def prepare_condition(image, mask=None):
    if mask is None:
        return image.convert("RGBA")
    if mask.size != image.size:
        raise ValueError("The guide mask and image must have the same size")
    values = np.asarray(mask.convert("L"))
    # Binary files can use 0/1 or 0/255. Ignore JPEG ringing in nonbinary masks.
    region = values > 0 if values.max() <= 1 else values >= 128
    return mark(image, region).convert("RGBA")


def guidance_kwargs(scale, negative):
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("Expected finite true CFG >= 1")
    options = {"true_cfg_scale": scale}
    if scale > 1:
        # Qwen 2.1 requires an explicit negative branch to enable CFG.
        options["negative_prompt"] = "" if negative is None else negative
    return options


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--image", required=True)
    p.add_argument("--mask", help="Opaque magenta region, white denotes the edit area")
    p.add_argument("--prompt", help="With a mask, describe what should replace the magenta area")
    p.add_argument("--label", choices=CLASSES, help="Use the pilot instruction with --mask")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--adapter", type=Path, help="Saved LoRA directory")
    source.add_argument("--tokens", type=Path, help="Token bank from train_zju_tokens.py")
    p.add_argument("--output", type=Path, default="outputs/zju_edit.png")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--true-cfg-scale", type=float, default=1.0)
    p.add_argument("--negative-prompt", help="Defaults to an empty prompt when guidance is on")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--cpu-offload", action="store_true")
    p.add_argument("--output-resolution", type=int, default=1024)
    a = p.parse_args()
    if not a.prompt and not (a.label and a.mask):
        p.error("Provide --prompt or both --label and --mask")
    if a.tokens and (not a.label or not a.mask or a.prompt):
        p.error("Use the trained instructions with --label, --mask and no custom --prompt for tokens")
    if a.cpu_offload and a.device != "cuda":
        p.error("--cpu-offload requires --device cuda")
    return a


def main():
    args = parse_args()
    import torch
    from diffusers import QwenImage21Pipeline
    from diffusers.utils import load_image

    cfg = guidance_kwargs(args.true_cfg_scale, args.negative_prompt)
    image = prepare_condition(load_image(args.image), Image.open(args.mask) if args.mask else None)
    prompt = args.prompt or prompt_for(args.label)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    if args.adapter:
        pipe.load_lora_weights(str(args.adapter))
    if args.tokens:
        from train_zju_tokens import FabricTokens

        tokens = FabricTokens(pipe, args.tokens)
        tokens.label = args.label
        if args.true_cfg_scale > 1:
            # The negative branch has no learned fabric token.
            encode = pipe.encode_prompt

            def conditional_embedding(*values, **options):
                tokens.label = args.label if options.get("prompt") == prompt else None
                try:
                    return encode(*values, **options)
                finally:
                    tokens.label = args.label

            pipe.encode_prompt = conditional_embedding
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(args.device)
    out = pipe(
        prompt=prompt,
        image=image,
        num_inference_steps=args.steps,
        output_resolution=args.output_resolution,
        generator=torch.Generator(args.device).manual_seed(args.seed),
        **cfg,
    ).images[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.output)
    print(f"saved {args.output} {out.size}")


if __name__ == "__main__":
    main()
