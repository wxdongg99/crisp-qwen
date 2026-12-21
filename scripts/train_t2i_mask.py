"""Validate mask targets, then run the unmodified Diffusers Qwen-Image-2.1 T2I trainer."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from dataset_spec import component
from t2i_policy import PRESET, budgets
from t2i_validation import TIMES, POSTERIOR_SEED, NOISE_SEED, validation_ids, summary
from zju_common import ROOT, atomic_json, digest, locked, read, require, staged_dir, write_csv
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
    heldout = {r["pixels"] for r in meta["rows"] if r["role"] == "evaluation"}
    for row, item in zip(rows, index["rows"]):
        name = component(row["file_name"])
        group = meta["groups"][item["group"]]
        source = meta["rows"][item["source"]]
        require(
            item["source"] in group["support"]
            and source["role"] == "support"
            and source["group"] == item["group"]
            and row["text"] == group["prompt"]
            and item["pixels"] not in heldout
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


def command(model, folder, out, size, steps, seed, checkpoint_steps=250, *, job=None, label=None):
    entry = (
        [str(TRAINER)]
        if job is None
        else [str(Path(__file__).with_name("t2i_monitor.py")), str(job), label or ""]
    )
    return [
        sys.executable,
        "-B",
        *entry,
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


def validation_steps(total, every, checkpoint):
    require(every >= 0, "Validation interval must be nonnegative")
    if not every:
        return []
    return sorted({*range(0, total, every), *range(0, total, checkpoint), total})


def collect_validation(root, runs, plan):
    """Pool only common steps. Missing measurements must not change the mixture of labels."""
    history = {}
    for key, folder in runs.items():
        with (folder / "validation.csv").open(newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
        expected = plan.get("by_group", {}).get(key, plan["steps"])
        require([int(r["step"]) for r in records] == expected, f"Incomplete validation in {folder}")
        history[key] = {int(r["step"]): r for r in records}
    if None in runs:
        return
    rows = []
    for step in plan["steps"]:
        scores = {key: float(history[key][step]["val_loss"]) for key in runs}
        train = mean(float(history[key][step]["train_loss"]) for key in runs) if step else None
        rows.append(dict(step=step, train_loss=train, **summary(scores, plan["ids"])))
    write_csv(root / "validation.csv", rows)


def monitoring(meta, lengths, checkpoint, every, alignment):
    require(alignment >= 0, "Alignment interval must be nonnegative")
    schedules = {key: validation_steps(n, every, checkpoint) for key, n in lengths.items()}
    common = sorted(set.intersection(*(set(s) for s in schedules.values())))
    plan = None
    if common:
        plan = dict(
            steps=common,
            every=every,
            ids=validation_ids(meta),
            time_indices=list(TIMES),
            posterior_seed=POSTERIOR_SEED,
            noise_seed=NOISE_SEED,
        )
        if None not in lengths:
            plan["by_group"] = schedules
    return plan, schedules


def launch(args):
    require(digest(TRAINER) == SOURCE_SHA, "Check the upstream trainer revision before running")
    data = args.panel.resolve()
    meta, split = verify(data, args.arm)
    lengths, checkpoint, preset = budgets(meta, args, read(PRESET))
    require(meta["per_class"] % 4 == 0, "Use multiples of four targets per label")
    require(
        checkpoint > 0
        and len(set(args.export_steps)) == len(args.export_steps)
        and all(0 < s <= min(lengths.values()) and s % checkpoint == 0 for s in args.export_steps),
        "Exports need distinct checkpoint multiples available for every selected LoRA",
    )
    plan, schedules = monitoring(meta, lengths, checkpoint, args.validation_steps, args.alignment_steps)
    vae = resolve_vae(args.model, args.vae)
    tag = dict(
        manifest=digest(data / "manifest.json"),
        arm=args.arm,
        trainer=SOURCE_SHA,
        model=str(Path(args.model).resolve()),
        vae=vae.identity,
        steps=next(iter(lengths.values())) if len(set(lengths.values())) == 1 else None,
        steps_by_group={k or "shared": n for k, n in lengths.items()},
        preset=digest(PRESET) if preset else None,
        checkpoint_steps=checkpoint,
        alignment_steps=args.alignment_steps,
        export_steps=args.export_steps,
        seed=args.seed,
        independent=None not in lengths,
        validation=plan,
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
        job = Path(cache) / "validation.json"
        runs = {}
        for key, n in lengths.items():
            if plan or args.alignment_steps:
                feature_steps = (
                    list(range(0, n + 1, args.alignment_steps)) if args.alignment_steps else []
                )
                atomic_json(
                    job,
                    dict(
                        panel=str(data),
                        manifest=tag["manifest"],
                        groups=list(split),
                        steps=schedules[key],
                        ids=plan["ids"] if plan else {},
                        feature_steps=feature_steps,
                        arm=args.arm,
                    ),
                )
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
            cmd = command(
                model,
                folder,
                out,
                meta["dataset"]["size"],
                n,
                args.seed,
                checkpoint,
                job=job if plan or args.alignment_steps else None,
                label=key,
            )
            subprocess.run(cmd, check=True, env=env)
            runs[key] = out
        if plan:
            collect_validation(root, runs, plan)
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
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--independent", action="store_true", help="Run one official trainer per defect")
    modes.add_argument(
        "--shared", dest="independent", action="store_false", help="Train one shared adapter"
    )
    p.set_defaults(independent=None)
    p.add_argument(
        "--alignment-steps",
        type=int,
        default=0,
        help="Log training-only head diagnostics every N updates. Zero disables them.",
    )
    p.add_argument("--steps", type=int, help="Override all per-defect optimizer budgets")
    p.add_argument("--checkpoint-steps", type=int, help="Override the interval for saving training state")
    p.add_argument(
        "--export-steps",
        type=int,
        nargs="+",
        default=[],
        help="Prepare renderable snapshots at these saved steps",
    )
    p.add_argument(
        "--validation-steps",
        type=int,
        default=100,
        help="Validate every N optimizer steps, also initially, on checkpoints and at the end. Set 0 to disable.",
    )
    p.add_argument("--seed", type=int, default=23)
    a = p.parse_args()
    with locked(a.out.parent / ("." + a.out.name + ".train.lock")):
        launch(a)
