"""Preserve the original paired-seed pilot layout with the shared renderer."""

import argparse
import hashlib
from pathlib import Path

from PIL import Image

from zju_common import digest, read
from zju_protocol import GUIDE_SLOTS, PILOT_RENDER_STEPS, RENDER_SEEDS
from zju_render import Batch, RenderSpec, render
from zju_run import identify
from zju_vae import add_vae, default_model, resolve_vae


def modes_for(tokens, only_lora):
    if tokens and only_lora:
        raise ValueError("--only-lora requires --adapter")
    if tokens:
        return ("tokens",)
    return ("lora",) if only_lora else ("qwen", "lora")


def launch_spec(args):
    """Keep resumed images tied to the same condition set and adapter."""
    if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Expected positive steps and distinct seeds")
    weights = args.tokens or args.adapter / "pytorch_lora_weights.safetensors"
    identity = dict(
        model=str(args.model),
        method="tokens" if args.tokens else "lora",
        sha256=digest(weights),
        manifest_sha256=digest(args.data / "manifest.json"),
        steps=args.steps,
        seeds=args.seeds,
    )
    if args.only_lora:
        identity["only_lora"] = True
    return identity


def check_launch(args):
    spec = launch_spec(args)
    args.dest.mkdir(parents=True, exist_ok=args.resume)
    identify(args.dest, "render", spec, "launch.json", args.resume)


def condition(data, row):
    name = "guide.png" if row["split"] == "val" else "base_guide.png"
    with Image.open(data / "pairs" / row["key"] / name) as f:
        return f.convert("RGBA")


def pilot_batches(data, rows, seeds, modes, steps):
    for mode in modes:
        for i, row in enumerate(rows):
            sha = hashlib.sha256(condition(data, row).tobytes()).hexdigest()
            records = [
                dict(
                    mode=mode,
                    setting=f"{mode}/{seed}",
                    key=row["key"],
                    split=row["split"],
                    seed=seed,
                    actual_seed=seed * 1000 + i,
                    steps=steps,
                    slots=GUIDE_SLOTS,
                    prompt=row["caption"],
                    condition_sha=sha,
                )
                for seed in seeds
            ]
            yield Batch(mode, [row], [(1.0, records)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path)
    source.add_argument("--tokens", type=Path)
    p.add_argument("--steps", type=int, default=PILOT_RENDER_STEPS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(RENDER_SEEDS))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only-lora", action="store_true", help="Generate only the adapted arm")
    a = p.parse_args()
    modes = modes_for(a.tokens, a.only_lora)
    manifest = read(a.data / "manifest.json")
    rows = [r for split in ("val", "holdout", "support") for r in manifest if r["split"] == split]
    info = launch_spec(a)
    spec = RenderSpec(
        a.data,
        a.dest,
        a.model,
        resolve_vae(a.model, a.vae),
        info["method"],
        "global",
        a.steps,
        resume=a.resume,
        weights=a.tokens or a.adapter,
        guide=condition,
    )
    render(spec, info, pilot_batches(a.data, rows, a.seeds, modes, a.steps))


if __name__ == "__main__":
    main()
