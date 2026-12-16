"""Preserve the original paired-seed pilot layout with the shared renderer."""

import argparse
from pathlib import Path

from zju_common import digest, read
from zju_protocol import PILOT_RENDER_STEPS, RENDER_SEEDS
from zju_render import pilot_batches, render
from zju_run import identify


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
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
    render(
        a,
        launch_spec(a),
        pilot_batches(a.data, rows, a.seeds, modes, a.steps),
        a.model,
        lambda row: (row["caption"],),
    )


if __name__ == "__main__":
    main()
