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

from crisp_qwen.data.spec import component
from research.t2i.t2i_policy import (
    PRESET,
    DEFAULT,
    MULTIPLIERS,
    RAW,
    DECAY,
    budgets,
    strategy_for,
    product_counts,
)
from research.t2i.t2i_ema import WEIGHTS, export_ema
from research.t2i.t2i_resume import fingerprint, latest, verify_state
from research.t2i.t2i_validation import TIMES, POSTERIOR_SEED, NOISE_SEED, validation_ids, summary
from crisp_qwen.core.io import ROOT, atomic_json, locked, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import add_vae, default_model, resolve_vae

TRAINER = ROOT / "third_party/diffusers/examples/dreambooth/train_dreambooth_lora_qwenimage21.py"
SOURCE_SHA = "affa894119a44b557790b1b9450af192a4a825ab33bae211273831f2615fa867"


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


def selected_groups(groups, key):
    if key is None:
        return list(groups)
    result = [g for g in groups if g == key or g.split("/")[0] == key]
    require(result, f"Unknown training route {key}")
    return result


def dest_for(root, key):
    if key is None:
        return root
    return root.joinpath(*(component(part) for part in key.split("/")))


def routes(manifest, weights, policy):
    receipt = dict(manifest=manifest, weights=weights)
    if policy:
        receipt["policy"] = policy
    return receipt


def export_snapshots(root, manifest, runs, steps, *, tag=None, verify=False):
    """Publish inference adapters. Optimizer checkpoints always keep raw parameters."""
    if not steps:
        return
    from contextlib import nullcontext

    policy = (tag or {}).get("policy")
    parent = root / "snapshots"
    with nullcontext(parent) if verify else staged_dir(parent) as stage:
        for step in steps:
            weights = {}
            for key, folder in runs.items():
                cp = folder / f"checkpoint-{step}"
                if tag:
                    verify_state(cp, step, fingerprint([tag, key]))
                src = cp / WEIGHTS
                out = dest_for(stage / str(step), key)
                if not verify:
                    out.mkdir(parents=True, exist_ok=True)
                require(src.is_file() and src.stat().st_size, f"Missing snapshot {src}")
                if policy and policy["decay"]:
                    export_ema(cp, step, out / WEIGHTS, verify=verify)
                elif not verify:
                    os.link(src, out / WEIGHTS)
                else:
                    require(digest(out / WEIGHTS) == digest(src), "Raw snapshot changed")
                weights[key or "shared"] = digest(out / WEIGHTS)
            meta = dict(policy, steps={k: step for k in weights}) if policy else None
            receipt = routes(manifest, weights, meta)
            target = stage / str(step) / "routes.json"
            if verify:
                require(read(target) == receipt, "Snapshot changed")
            else:
                atomic_json(target, receipt)


def command(model, folder, out, size, steps, seed, checkpoint_steps=250, *, job=None, label=None):
    entry = (
        [str(TRAINER)] if job is None else [str(ROOT / "scripts/t2i_monitor.py"), str(job), label or ""]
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
        scores = {}
        for key in runs:
            record = history[key][step]
            for label in selected_groups(plan["ids"], key):
                require(label == key or label in record, f"Missing per-defect validation for {label}")
                scores[label] = float(record[label] if label in record else record["val_loss"])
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


def finished(folder, registry, route):
    if route not in registry:
        return False
    require(digest(folder / WEIGHTS) == registry[route], f"Completed adapter changed: {route}")
    return True


def worker_command(job, tag, meta, key, model, folder, out, start):
    plan = tag["validation"]
    schedule = plan["by_group"][key] if key and plan else (plan["steps"] if plan else [])
    n = tag["steps_by_group"][key or "shared"]
    size = meta["dataset"]["size"]
    interval = tag["alignment_steps"]
    atomic_json(
        job,
        dict(
            panel=tag["options"]["panel"],
            manifest=tag["manifest"],
            groups=list(meta["groups"]),
            active_groups=selected_groups(meta["groups"], key),
            ema_steps=n if tag.get("policy", {}).get("decay") else None,
            steps=schedule,
            ids=plan["ids"] if plan else {},
            feature_steps=list(range(0, n + 1, interval)) if interval else [],
            arm=tag["arm"],
            identity=fingerprint([tag, key]),
        ),
    )
    argv = command(model, folder, out, size, n, tag["seed"], tag["checkpoint_steps"], job=job, label=key)
    if start:
        argv.extend(["--resume_from_checkpoint", f"checkpoint-{start}"])
    return argv


def training_plan(args, data, meta, saved):
    args.legacy = bool(saved and "strategy" not in saved["options"])
    strategy = strategy_for(args)
    lengths, checkpoint, preset = budgets(meta, args, read(PRESET))
    ema = strategy in MULTIPLIERS
    require(meta["per_class"] % 4 == 0, "Use multiples of four targets per label")
    require(
        checkpoint > 0
        and len(set(args.export_steps)) == len(args.export_steps)
        and all(
            0 < s <= min(lengths.values())
            and (s % checkpoint == 0 or (ema and all(s == n for n in lengths.values())))
            for s in args.export_steps
        ),
        "Exports need distinct checkpoint multiples available for every selected LoRA",
    )
    plan, _ = monitoring(meta, lengths, checkpoint, args.validation_steps, args.alignment_steps)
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
        independent=strategy is None and None not in lengths,
        validation=plan,
        options=dict(
            panel=str(data),
            model=str(Path(args.model).resolve()),
            vae=args.vae,
            arm=args.arm,
            independent=args.independent,
            steps=args.steps,
            checkpoint_steps=args.checkpoint_steps,
            seed=args.seed,
            validation_steps=args.validation_steps,
            alignment_steps=args.alignment_steps,
            export_steps=args.export_steps,
        ),
    )
    if not args.legacy:
        tag["options"]["strategy"] = strategy
    if strategy:
        tag["policy"] = dict(
            strategy=strategy,
            counts=product_counts(meta),
            decay=DECAY if ema else None,
            scope="product" if None not in lengths else "shared",
            steps=tag["steps_by_group"],
        )
        print("Shared T2I", tag["policy"], flush=True)
    return tag, lengths, vae


def targets(cache, data, arm, split, key):
    folder = data / arm
    if key is None:
        return folder
    subset = dest_for(Path(cache) / "targets", key)
    subset.mkdir(parents=True)
    part = [row for g in selected_groups(split, key) for row in split[g]]
    for row in part:
        name = row["file_name"]
        (subset / name).symlink_to(folder / name)
    (subset / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))
    return subset


def finish_route(tag, key, out, start, n):
    ema = tag.get("policy", {}).get("decay")
    if not ema and start != n:
        return
    # A crash after the final checkpoint must not add an update or expose raw weights as EMA.
    src = out / f"checkpoint-{n}"
    verify_state(src, n, fingerprint([tag, key]))
    if ema:
        export_ema(src, n, out / WEIGHTS)
    elif not (out / WEIGHTS).exists():
        os.link(src / WEIGHTS, out / WEIGHTS)
    else:
        from safetensors.torch import load_file

        a, b = (load_file(str(p / WEIGHTS)) for p in (src, out))
        require(
            a.keys() == b.keys() and all(a[k].equal(b[k]) for k in a),
            "Final adapter differs from checkpoint",
        )


def launch(args):
    require(digest(TRAINER) == SOURCE_SHA, "Check the upstream trainer revision before running")
    require(args.panel is not None, "A new run requires --panel")
    data = args.panel.resolve()
    meta, split = verify(data, args.arm)
    root = args.out.resolve()
    saved = read(root / "training.json") if args.resume else None
    tag, lengths, vae = training_plan(args, data, meta, saved)
    registry = root / "completed.json"
    completed = {}
    if args.resume:
        require(saved == tag, "Different T2I configuration or data")
        if registry.is_file():
            completed = read(registry)
        require(set(completed) <= set(tag["steps_by_group"]), "Unknown completed route")
    else:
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
            route = key or "shared"
            out = dest_for(root, key)
            runs[key] = out
            if finished(out, completed, route):
                print("Verified completed adapter", route, flush=True)
                continue
            start = latest(out) if args.resume else 0
            require(
                start <= n
                and (
                    start % tag["checkpoint_steps"] == 0
                    or (tag.get("policy", {}).get("decay") and start == n)
                ),
                "Checkpoint outside the run schedule",
            )
            if start:
                print("Restoring", route, "from", start, flush=True)
            elif args.resume:
                require(not (out / WEIGHTS).exists(), "Unregistered adapter without a checkpoint")
                print("No saved update for", route, "starting at step zero", flush=True)
            if start < n:
                folder = targets(cache, data, args.arm, split, key)
                cmd = worker_command(job, tag, meta, key, model, folder, out, start)
                subprocess.run(cmd, check=True, env=env)
            finish_route(tag, key, out, start, n)
            completed[route] = digest(out / WEIGHTS)
            atomic_json(registry, completed)
        if tag["validation"]:
            collect_validation(root, runs, tag["validation"])
        weights = {key or "shared": digest(folder / WEIGHTS) for key, folder in runs.items()}
        export_snapshots(
            root,
            tag["manifest"],
            runs,
            args.export_steps,
            tag=tag,
            verify=args.resume and (root / "snapshots").exists(),
        )
        atomic_json(root / "routes.json", routes(tag["manifest"], weights, tag.get("policy")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--panel", type=Path)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore the saved plan and latest complete checkpoint per adapter",
    )
    p.add_argument("--arm", choices=["repeat", "augment"], default="repeat")
    p.add_argument("--out", type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--independent", action="store_true", help="Run one official trainer per defect")
    modes.add_argument(
        "--shared", dest="independent", action="store_false", help="Train one shared adapter"
    )
    p.set_defaults(independent=None)
    p.add_argument(
        "--strategy",
        choices=[*MULTIPLIERS, RAW],
        help=f"Shared LoRA per product (default {DEFAULT}). Explicit --steps and --independent retain raw training.",
    )
    p.add_argument(
        "--alignment-steps",
        type=int,
        default=0,
        help="Log training-only head diagnostics every N updates. Zero disables them.",
    )
    p.add_argument(
        "--steps", type=int, help="Manual raw LoRA budget. Mutually exclusive with --strategy."
    )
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
    if a.strategy and (a.independent or a.steps is not None):
        p.error("--strategy conflicts with --independent and --steps")
    with locked(a.out.parent / ("." + a.out.name + ".train.lock")):
        if a.resume:
            file = a.out / "training.json"
            require(file.is_file(), "Missing training.json for --resume")
            options = read(file).get("options")
            require(options, "Legacy run has no saved shuffle state")
            p.set_defaults(**options)
            a = p.parse_args()
        launch(a)
