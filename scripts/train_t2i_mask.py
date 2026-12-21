"""Validate mask targets, then run the unmodified Diffusers Qwen-Image-2.1 T2I trainer."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from dataset_spec import component
from zju_common import ROOT, atomic_json, digest, locked, read, require, staged_dir
from zju_vae import add_vae, default_model, resolve_vae

TRAINER = ROOT / "third_party/diffusers/examples/dreambooth/train_dreambooth_lora_qwenimage21.py"
SOURCE_SHA = "affa894119a44b557790b1b9450af192a4a825ab33bae211273831f2615fa867"
WEIGHTS = "pytorch_lora_weights.safetensors"


def verify(panel, arm):
    meta = read(panel / "manifest.json")
    file = panel / (arm + ".json")
    require(digest(file) == meta["targets"][arm], "Training index changed")
    index = read(file)
    captions = panel / arm / "metadata.jsonl"
    require(digest(captions) == index["metadata"], "Changed captions")
    rows = [json.loads(s) for s in captions.read_text().splitlines()]
    split = {key: [] for key in meta["groups"]}
    require(len(rows) == len(index["rows"]), "Wrong number of targets")
    for row, item in zip(rows, index["rows"]):
        name = component(row["file_name"])
        group = meta["groups"][item["group"]]
        source = meta["rows"][item["source"]]
        require(
            item["source"] in group["support"]
            and source["role"] == "support"
            and source["group"] == item["group"]
            and row["text"] == group["prompt"]
            and name == item["file"]
            and digest(panel / arm / name) == item["sha"],
            "Unpaired or modified target",
        )
        split[item["group"]].append(row)
    require(all(len(x) == meta["per_class"] for x in split.values()), "Unbalanced panel")
    names = {row["file_name"] for row in rows}
    require(
        len(names) == len(rows)
        and names | {"metadata.jsonl"} == {p.name for p in (panel / arm).iterdir()},
        "Missing, duplicate or additional targets",
    )
    return meta, split


def export_snapshots(root, manifest, runs, steps):
    """Index requested upstream checkpoints without copying optimizer files or weights."""
    if not steps:
        return
    with staged_dir(root / "snapshots") as stage:
        for step in steps:
            weights = {}
            for key, folder in runs.items():
                src = folder / f"checkpoint-{step}" / WEIGHTS
                out = stage / str(step)
                if key is not None:
                    category, defect = map(component, key.split("/"))
                    out = out / category / defect
                out.mkdir(parents=True, exist_ok=True)
                require(src.is_file() and src.stat().st_size, f"Missing snapshot {src}")
                os.link(src, out / WEIGHTS)
                weights[key or "shared"] = digest(src)
            atomic_json(stage / str(step) / "routes.json", dict(manifest=manifest, weights=weights))


def command(model, folder, out, size, steps, seed, checkpoint_steps=250):
    return [
        sys.executable,
        "-B",
        str(TRAINER),
        "--pretrained_model_name_or_path",
        str(model),
        "--dataset_name",
        str(folder),
        "--image_column",
        "image",
        "--caption_column",
        "text",
        "--instance_prompt",
        "A binary segmentation mask of a defect.",
        "--resolution",
        str(size),
        "--center_crop",
        "--cache_latents",
        "--mixed_precision",
        "bf16",
        "--train_batch_size",
        "4",
        "--gradient_accumulation_steps",
        "1",
        "--rank",
        "4",
        "--lora_alpha",
        "4",
        "--learning_rate",
        "1e-4",
        "--lr_scheduler",
        "constant",
        "--lr_warmup_steps",
        "0",
        "--seed",
        str(seed),
        "--max_train_steps",
        str(steps),
        "--checkpointing_steps",
        str(checkpoint_steps),
        "--report_to",
        "tensorboard",
        "--skip_final_inference",
        "--output_dir",
        str(out),
    ]


def launch(args):
    require(digest(TRAINER) == SOURCE_SHA, "Check the upstream trainer revision before running")
    data = args.panel.resolve()
    meta, split = verify(data, args.arm)
    require(
        args.steps > 0 and meta["per_class"] % 4 == 0,
        "Use a positive budget and multiples of four targets per label",
    )
    require(
        args.checkpoint_steps > 0
        and len(set(args.export_steps)) == len(args.export_steps)
        and all(0 < s <= args.steps and s % args.checkpoint_steps == 0 for s in args.export_steps),
        "Exports need distinct checkpoint multiples within the training budget",
    )
    vae = resolve_vae(args.model, args.vae)
    tag = dict(
        manifest=digest(data / "manifest.json"),
        arm=args.arm,
        trainer=SOURCE_SHA,
        model=str(Path(args.model).resolve()),
        vae=vae.identity,
        steps=args.steps,
        checkpoint_steps=args.checkpoint_steps,
        export_steps=args.export_steps,
        seed=args.seed,
        independent=args.independent,
    )
    root = args.out.resolve()
    require(not root.exists(), f"Refusing to replace {root}")
    root.mkdir(parents=True)
    atomic_json(root / "training.json", tag)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    with TemporaryDirectory(dir=root) as cache:
        # Use the selected full VAE via a local model view. Upstream and base weights stay untouched.
        model = Path(cache) / "model"
        model.mkdir()
        for name in ("text_encoder", "processor", "transformer", "scheduler", "model_index.json"):
            (model / name).symlink_to((Path(args.model) / name).resolve(strict=True))
        (model / "vae").symlink_to(vae.path.resolve(strict=True))
        runs = {}
        for key in split if args.independent else [None]:
            out = root
            folder = data / args.arm
            if key is not None:
                category, defect = map(component, key.split("/"))
                out = root / category / defect
                subset = Path(cache) / "targets" / category / defect
                subset.mkdir(parents=True)
                for row in split[key]:
                    name = row["file_name"]
                    (subset / name).symlink_to(folder / name)
                (subset / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in split[key]))
                folder = subset
            subprocess.run(
                command(
                    model,
                    folder,
                    out,
                    meta["dataset"]["size"],
                    args.steps,
                    args.seed,
                    args.checkpoint_steps,
                ),
                check=True,
                env=env,
            )
            runs[key] = out
        weights = {key or "shared": digest(folder / WEIGHTS) for key, folder in runs.items()}
        export_snapshots(root, tag["manifest"], runs, args.export_steps)
        atomic_json(root / "routes.json", dict(manifest=tag["manifest"], weights=weights))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--panel", required=True, type=Path)
    p.add_argument("--arm", choices=["repeat", "augment"], default="repeat")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--independent", action="store_true", help="Run one official training process per defect"
    )
    p.add_argument("--steps", type=int, default=500, help="Optimizer steps per trained LoRA")
    p.add_argument(
        "--checkpoint-steps", type=int, default=250, help="Save upstream state every N updates"
    )
    p.add_argument(
        "--export-steps",
        type=int,
        nargs="+",
        default=[],
        help="Prepare renderable snapshots at these saved steps",
    )
    p.add_argument("--seed", type=int, default=23)
    a = p.parse_args()
    with locked(a.out.parent / ("." + a.out.name + ".train.lock")):
        launch(a)
