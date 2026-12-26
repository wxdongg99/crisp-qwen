"""Text-only, three-LoRA industrial synthesis. No source, reference photo or ground truth at inference."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

from crisp_qwen.core.guidance import guidance_kwargs
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.images import mark
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.generation.qwen.vae import default_model, pipeline, resolve_vae
from research.t2i.t2i_mask_render import binarize, mask_threshold, valid

ROLES = ("background", "shape", "edit")


def resolve(profile):
    """The experiment exports relative, SHA-bound weight names, without real examples."""
    meta = read(profile)
    require(meta.get("schema") == "m2m-text-v1", "Unknown synthesis profile")
    roles = {}
    for role in ROLES:
        entry = meta[role]
        weight = (profile.parent / entry["file"]).resolve()
        require(
            weight.suffix == ".safetensors" and digest(weight) == entry["sha256"],
            f"Changed {role} weights",
        )
        require(entry["text"].strip(), f"Missing prompt for {role}")
        roles[role] = (weight, entry["text"])
    require(len({meta[r]["sha256"] for r in ROLES}) == 3, "Each role needs its own weights")
    return meta, roles


def choose_mask(draw, stage, seed, threshold, attempts):
    """Keep rejected attempts. No hidden resampling for shape, size, location or score."""
    mask_threshold(threshold)
    require(attempts > 0 and seed >= 0, "Bad candidate range")
    rows = []
    for i in range(attempts):
        raw = draw("shape", seed + i)
        require(raw.size == (256, 256), "Unexpected mask resolution")
        candidate = binarize(raw, threshold)
        path = stage / f"shape-{i:03d}.png"
        raw.save(path)
        ok = valid(candidate)
        rows.append(dict(seed=seed + i, area=int(candidate.sum()), raw=digest(path), valid=bool(ok)))
        if ok:
            Image.fromarray(candidate.astype("uint8") * 255).save(stage / "mask.png")
            return candidate, rows
    return None, rows


def load(args, roles):
    import torch
    from diffusers import QwenImage21Pipeline

    vae = resolve_vae(args.model)
    pipe = pipeline(QwenImage21Pipeline, args.model, vae, torch.bfloat16)
    if args.resident:
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    active = None

    @torch.inference_mode()
    def draw(role, seed, image=None):
        nonlocal active
        file, prompt = roles[role]
        if active != role:
            if active is not None:
                pipe.unload_lora_weights()
            pipe.load_lora_weights(str(file.parent), weight_name=file.name, local_files_only=True)
            active = role
        options = guidance_kwargs(args.cfg if role == "edit" else 1, None)
        if image is not None:
            options.update(image=image.convert("RGBA"))
        result = pipe(
            prompt=prompt,
            output_resolution=256,
            width=256,
            height=256,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            num_inference_steps=40,
            **options,
        )
        require(
            pipe.num_timesteps == 40 and result.images[0].size == (256, 256),
            "Unexpected solver or output",
        )
        return result.images[0].convert("RGB")

    return draw, vae.identity


def synthesize(args, stage, draw):
    mask, attempts = choose_mask(draw, stage, args.mask_seed, args.threshold, args.attempts)
    if mask is None:
        return dict(valid=False, attempts=attempts)
    base = draw("background", args.background_seed)
    require(base.size == (256, 256), "Unexpected background resolution")
    base.save(stage / "background.png")
    decision = None
    if args.periodic:
        # The reference environment contains scipy and OpenCV; it never loads image model weights.
        dest = stage / "restored"
        subprocess.run(
            [
                args.cpu_python,
                "-m",
                "research.m2m",
                "normal",
                "--image",
                str(stage / "background.png"),
                "--out",
                str(dest),
                "--policy",
                args.periodic,
            ],
            check=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )
        decision = read(dest / "record.json")
        require(
            decision["source"] == digest(stage / "background.png")
            and decision["output"] == digest(dest / "image.png"),
            "Unbound restoration",
        )
        with Image.open(dest / "image.png") as restored:
            base = restored.convert("RGB")
    guide = mark(base, mask)
    guide.save(stage / "guide.png")
    image = draw("edit", args.edit_seed, guide)
    require(image.size == base.size, "Unaligned result")
    image.save(stage / "image.png")
    return dict(valid=True, attempts=attempts, restoration=decision)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=default_model())
    p.add_argument("--background-seed", type=int, required=True)
    p.add_argument("--mask-seed", type=int, required=True)
    p.add_argument("--edit-seed", type=int, required=True)
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Half-intensity research profile; does not change the standalone mask generator",
    )
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument(
        "--periodic",
        choices=("adaptive", "value", "local", "first"),
        help="Restore the blank, before marking and editing",
    )
    p.add_argument("--cpu-python", default=os.environ.get("CRISP_PYTHON", sys.executable))
    p.add_argument(
        "--resident", action="store_true", help="Keep all modules on GPU instead of offloading"
    )
    args = p.parse_args(argv)
    require(
        min(args.background_seed, args.mask_seed, args.edit_seed) >= 0 and args.attempts > 0,
        "Bad seeds or count",
    )
    mask_threshold(args.threshold)
    guidance_kwargs(args.cfg, None)
    meta, roles = resolve(args.profile)
    with staged_dir(args.out) as stage:
        draw, vae = load(args, roles)
        result = synthesize(args, stage, draw)
        files = {v.name: digest(v) for v in sorted(stage.glob("*.png"))}
        atomic_json(
            stage / "record.json",
            dict(
                **result,
                files=files,
                profile=meta,
                profile_sha=digest(args.profile),
                steps=40,
                vae=vae,
                background_seed=args.background_seed,
                edit_seed=args.edit_seed,
                threshold=args.threshold,
                cfg=args.cfg,
                periodic=args.periodic,
                runner=digest(Path(__file__)),
            ),
        )
    require(result["valid"], "All masks failed; see saved attempts in the output directory")
    print(args.out / "image.png", flush=True)


if __name__ == "__main__":
    main()
