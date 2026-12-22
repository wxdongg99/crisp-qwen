"""Audit spatial contributions to unweighted T2I velocity MSE at fixed noise levels."""

import argparse
from pathlib import Path

import numpy as np

from research.t2i.t2i_validation import TIMES, fixed_input, references, summary, velocity_error
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_mask_render import condition
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import add_vae, default_model, pipeline, resolve_vae


def fractions(error, area):
    """Per-example averages, so that area * fg + (1 - area) * bg reconstructs full MSE."""
    require(error.shape == area.shape and error.ndim == 2, "Expected one weight per latent position")
    fg = (error * area).sum(1)
    bg = (error * (1 - area)).sum(1)
    n = area.sum(1)
    length = error.shape[1]
    require((n > 0).all() and (n < length).all(), "Empty foreground or background")
    return n / length, fg / n, bg / (length - n)


def errors(pipe, emb, mask, index):
    import torch

    batch = fixed_input(pipe, mask, index)
    e = velocity_error(pipe.transformer, emb, batch)
    x = torch.from_numpy(mask).cuda().view(1, 1, 256, 256).float()
    sigma = batch[-1]
    ratio = torch.nn.functional.avg_pool2d(x, 16).flatten(1).expand_as(e).double()
    result = {"sigma": sigma.flatten().tolist(), "loss": e.mean(1).tolist()}
    for prefix, area in (("soft", ratio), ("hit", (ratio > 0).double())):
        for key, values in zip(("area", "fg", "bg"), fractions(e, area)):
            result[f"{prefix}_{key}"] = values.tolist()
    return result


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    manifest = args.panel / "manifest.json"
    meta, raw, validation = references(args.panel)
    groups = meta["groups"]
    selected = (
        validation if args.split == "validation" else {k: v["evaluation"] for k, v in groups.items()}
    )
    root = args.lora_root or args.lora
    ids = list(groups) if args.lora_root else (["shared"] if args.lora else [])
    weights = {k: digest((root / k if args.lora_root else root) / WEIGHTS) for k in ids}
    if args.lora_root or (root and (root / "routes.json").exists()):
        require(
            read(root / "routes.json") == dict(manifest=digest(manifest), weights=weights),
            "Mismatched adapter or panel",
        )
    rows = []
    with staged_dir(args.out) as out, torch.inference_mode():
        pipe = pipeline(
            QwenImage21Pipeline, args.model, resolve_vae(args.model, args.vae), torch.bfloat16
        )
        if args.split == "validation":
            # DreamBooth explicitly casts the full module, including the non-persistent
            # timestep frequency buffer. Loading BF16 parameters alone leaves it FP32.
            pipe.transformer.to(dtype=torch.bfloat16)
        prompts, _ = condition(pipe, groups, False)
        if args.lora:
            pipe.load_lora_weights(str(root), local_files_only=True)
        for j, label in enumerate(groups):
            if args.lora_root:
                name = f"branch{j}"
                pipe.load_lora_weights(str(root / label), adapter_name=name, local_files_only=True)
                pipe.set_adapters(name)
                require(pipe.get_active_adapters() == [name], "Incorrect branch")
            for idx in selected[label]:
                info = meta["rows"][idx]
                require(info["role"] == "evaluation" and info["group"] == label, "Unexpected reference")
                entries = errors(pipe, prompts[label], raw[idx], idx)
                for n, t in enumerate(TIMES):
                    rows.append(
                        dict(
                            group=label,
                            index=idx,
                            image=info["image"],
                            time_index=t,
                            **{key: values[n] for key, values in entries.items()},
                        )
                    )
        require(
            len(rows) == len(TIMES) * sum(map(len, selected.values()))
            and len({(r["index"], r["time_index"]) for r in rows}) == len(rows)
            and np.isfinite([r["loss"] for r in rows]).all(),
            "Invalid evaluation coverage",
        )
        losses = {k: float(np.mean([r["loss"] for r in rows if r["group"] == k])) for k in selected}
        stats = summary(losses, selected)
        print(
            f"{args.split}: loss={stats['val_loss']:.8f}, masks={stats['images']}, draws={stats['draws']}"
        )
        write_csv(out / "velocity.csv", rows)
        atomic_json(
            out / "receipt.json",
            dict(
                weights=weights,
                summary=stats,
                split=args.split,
                precision="trainer_bf16" if args.split == "validation" else "pipeline",
                reference=meta["reference"],
                manifest=digest(manifest),
                samples=len(rows),
                sha=digest(out / "velocity.csv"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument(
        "--split",
        choices=["evaluation", "validation"],
        default="evaluation",
        help="Use validation for the live training protocol. Evaluation retains the full historical panel and pipeline precision.",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", action="store_true", help="Evaluate the unadapted model at step 0")
    for flag in ("lora", "lora-root"):
        source.add_argument("--" + flag, type=Path)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
