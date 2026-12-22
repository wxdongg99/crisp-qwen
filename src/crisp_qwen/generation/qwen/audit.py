"""Audit LFP and whole-image ablations against the cached views and FP32 resume snapshots."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from crisp_qwen.data.spec import panel_for
from crisp_qwen.generation.qwen.augment import DYNAMIC, DEFAULT_PROBABILITY, LEGACY, augmentation_options
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.compact import FORMAT, linear_matrix
from crisp_qwen.generation.qwen.views import (
    FLOW,
    examples,
    reduce_mask,
    snapshot_steps,
    validate_manifest,
    area_coverage,
    source_info,
)
from crisp_qwen.generation.qwen.batches import schedule_sha, training_schedule, validation_rows
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.geometry import GRID, SIZE, LATENT_CHANNELS, TAIL_COUNT, TARGET_TOKENS
from crisp_qwen.generation.qwen.condition import PROMPT


def validate_inputs(root, pilot):
    src = root / "inputs"
    meta = read(src / "views.json")
    require(
        digest(pilot / "data/manifest.json") == meta["source_sha256"], "Views belong to a different pilot"
    )
    require(digest(src / "views.npz") == meta["arrays_sha256"], "Training array digest mismatch")
    data = np.load(src / "views.npz")
    mask = data["mask"]
    images = data["target"]
    area = data["coverage"]
    rows = meta["rows"]
    n = validate_manifest(meta)
    validation = len(panel_for(meta).val)
    require(
        source_info(pilot / "data") == ({"unit": meta["unit"]} if "unit" in meta else {}),
        "Unexpected dataset identity",
    )
    pooled = meta.get("projection") == "area"
    require(len(rows) == len(images) == n + validation and n > 0, "Wrong view count")
    require(
        np.array_equal(
            (
                area_coverage(torch.from_numpy(mask[:, None]))
                if pooled
                else reduce_mask(torch.from_numpy(data["lfp32"][:, None]))
            ).numpy(),
            area,
        ),
        "Coverage disagrees with projected masks",
    )
    with safe_open(root / "features.safetensors", framework="pt") as f:
        require(
            f.metadata()["views_sha"] == digest(src / "views.json"),
            "Feature cache belongs to different views",
        )
        subset = "row_ids" in f.keys()
        require(subset == ("parent" in f.metadata()), "Invalid continuation metadata")
        cached = area
        if subset:
            ids = f.get_tensor("row_ids").numpy()
            require(
                ids.ndim == 1
                and ids.dtype == np.int64
                and len(ids) > validation
                and (np.diff(ids) > 0).all()
                and ids[0] >= 0
                and np.array_equal(ids[-validation:], np.arange(n, n + validation)),
                "Changed validation indices",
            )
            cached = area[ids]
        require(np.array_equal(f.get_tensor("mask").numpy(), cached), "Cached masks differ from coverage")
        require(
            list(f.get_slice("target").get_shape()) == [len(cached), TARGET_TOKENS, LATENT_CHANNELS],
            "Invalid target latent dimensions",
        )
    mode = meta.get("augmentation", LEGACY)
    if not pooled and mode in DYNAMIC:
        recovered = [i for i, row in enumerate(rows) if "projection_fallback" in row]
        require(len(recovered) == meta["recovered"], "Invalid fallback count")
        support = data["lfp32"]
        for j in recovered:
            row = rows[j]
            require(
                row["split"] == "train" and row["view"] > 0 and row["projection_fallback"] == "max_pool",
                "Unexpected fallback",
            )
            require(
                np.array_equal(mask[j].reshape(32, 8, 32, 8).any((1, 3)), support[j]),
                "Invalid fallback support",
            )
    for j, (x, m, r) in enumerate(
        examples(
            pilot / "data",
            meta["views"],
            meta["seed"],
            meta.get("steps_per_pattern"),
            meta.get("augment_probability", DEFAULT_PROBABILITY),
            mode,
        )
    ):
        require(
            np.array_equal(images[j], x) and np.array_equal(mask[j], m), "Augmentation replay differs"
        )
        require(
            all(v == rows[j].get(k) for k, v in r.items() if k != "crop")
            and list(r.get("crop", [])) == rows[j].get("crop", []),
            "Augmentation metadata differs",
        )
        require(
            int(m.sum()) == rows[j]["raw"] and (not pooled and m.mean() > 0.2) == rows[j]["bilinear"],
            "Wrong mask area or interpolation",
        )
    heldout = [r for r in read(pilot / "data/manifest.json") if r["split"] != "train"]
    for arrays, key in ((images, "rgb_sha256"), (mask, "mask_sha256")):
        unseen = {r[key] for r in heldout}
        train = {hashlib.sha256(x.tobytes()).hexdigest() for x in arrays[:n]}
        require(train.isdisjoint(unseen), "Training contains held-out pixels")
    patch = SIZE // GRID
    counts = mask.reshape(-1, GRID, patch, GRID, patch).sum((2, 4)).reshape(-1, TARGET_TOKENS)
    recall = ((area > 0) * counts).sum(1) / counts.sum(1)
    require((recall > 0).all() and (area.mean(1) < 1).all(), "Invalid projected mask coverage")
    return dict(
        training=n,
        validation=validation,
        unique_training=len({hashlib.sha256(im.tobytes()).digest() for im in images[:n]}),
        fallback=sum(r["bilinear"] for r in rows[:n]),
        empty=int((area.sum(1) == 0).sum()),
        median_fraction=float(np.median(area[:n].mean(1))),
        min_recall=float(recall[:n].min()),
        full_coverage=int((recall[:n] == 1).sum()),
        median_recall=float(np.median(recall[:n])),
    )


def check_optimizer(state, config):
    groups = state["optimizer"]["param_groups"]
    require(all(g["weight_decay"] == config["wd"] for g in groups), "Weight decay mismatch")
    if config["optimizer"] == "Muon":
        require(
            all(groups[0][key] == value for key, value in config["muon"].items()),
            "Muon hyperparameters changed",
        )
    else:
        require(config["optimizer"] == "AdamW", "Unknown optimizer")
    for entry in state["optimizer"]["state"].values():
        if config["optimizer"] == "Muon":
            momentum = entry["momentum_buffer"]
            require(
                momentum.dtype == torch.float32 and torch.isfinite(momentum).all(),
                "Invalid Muon momentum",
            )
            require(momentum.shape in ((4096, 8), (8, 4096)), "Unexpected Muon matrix shape")
        else:
            require(
                torch.isfinite(entry["exp_avg"]).all() and torch.isfinite(entry["exp_avg_sq"]).all(),
                "Nonfinite Adam moments",
            )


def audit_snapshot(folder, config, step):
    v = read(folder / "validation.json")
    require(v["step"] == step == v["history_length"], "Step count disagrees with snapshot history")
    from crisp_qwen.generation.adapters.registry import ADAPTERS, storage

    policy = ADAPTERS[config.get("tune", "lora")]
    compact = config.get("storage") == "compact"
    adapter = folder / storage(config).filename
    require(digest(adapter) == v["adapter_sha"], "Export digest mismatch")
    state_file = folder / ("resume.pt" if compact else "state.pt")
    exported = load_file(str(adapter))
    if compact:
        require(
            v["run_id"] == config["run_id"] and v["pattern"] == config.get("pattern"),
            "Snapshot run or pattern changed",
        )
        with safe_open(adapter, framework="pt") as f:
            require(
                f.metadata() == {"format": FORMAT, "initial": config["initial"]},
                "Compact metadata differs from initial model",
            )
        require(sum(map(linear_matrix, exported)) == 7 * TAIL_COUNT, "Unexpected compact matrix count")
        require(
            all(x.dtype == torch.uint8 and x.numel() for k, x in exported.items() if linear_matrix(k)),
            "Invalid compressed matrix data",
        )
        if (folder.parent / "latest").read_text().strip() != folder.name:
            require(not state_file.exists(), "Old resume not retired")
            return v["metrics"]
    require(digest(state_file) == v["state_sha"], "State digest mismatch")
    state = torch.load(state_file, map_location="cpu", weights_only=True, mmap=True)
    require(state["step"] == step and state["config"] == config, "Wrong state step or configuration")
    require("cuda_rng" in state and "torch_rng" in state, "Missing CPU or CUDA random state")
    policy.verify_extra(folder, v, state)
    policy.check_steps(
        state, [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    )
    policy.audit_weights(config, state, exported, v)
    check_optimizer(state, config)
    return v["metrics"]


def validate_stats(row, arm):
    require(
        all(math.isfinite(row[k]) for k in ["global", "foreground", "background", "objective"]),
        "Nonfinite validation losses",
    )
    require(
        math.isclose(
            row["objective"],
            row["global"] if arm == "global" else 0.5 * (row["foreground"] + row["background"]),
            rel_tol=1e-6,
            abs_tol=1e-9,
        ),
        "Loss disagrees with configured objective",
    )


def audit_plans(root, arms, through, independent, require_tail=False):
    plans = [read(root / arm / "config.json") for arm in arms]
    a = plans[0]
    if independent:
        require(len(set(arms)) == len(arms), "Repeated arm name")
        for cfg in plans:
            require(not cfg["smoke"], "Smoke checkpoint")
            if require_tail:
                require(
                    cfg["tune"] == "tail" and cfg["prompt"] == PROMPT, "Unexpected tail prompt or adapter"
                )
            require(
                all(
                    cfg.get(k) == a.get(k)
                    for k in (
                        "tune",
                        "prompt",
                        "vae",
                        "storage",
                        "rank",
                        "alpha",
                        "augmentation",
                        "augment_probability",
                    )
                ),
                "Mismatched adapters",
            )
            for key in (
                "initial",
                "views_sha",
                "cache_sha",
                "objective",
                "lr",
                "steps",
                "seed",
                "validation_indices",
                "optimizer",
                "model",
            ):
                require(cfg[key] == a[key], f"Mismatched {key}")
    else:
        b = plans[1]
        require(a["objective"] == "lfp" and b["objective"] == "global", "Wrong comparison objectives")
        require(
            {**a, "objective": "global"} == b and not a["smoke"], "Training arms differ beyond objective"
        )
        require(through in snapshot_steps(a["steps"]), "No snapshot at requested step")
    require(a["cache_sha"] == digest(root / "features.safetensors"), "Training cache digest mismatch")
    require(a["views_sha"] == digest(root / "inputs/views.json"), "Training views digest mismatch")
    return plans


def check_history(d, cfg, step, prev, stream, order, schedule, meta):
    pattern = cfg.get("pattern")
    log = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
    require(
        log[: len(prev)] == prev and len(log) == step,
        "History missing or inconsistent with prior snapshot",
    )
    for i in range(len(prev), len(log)):
        row = log[i]
        require(
            row["step"] == i + 1 and row["view"] == order[i] and row["index"] == schedule[i],
            "Wrong view or timestep in history",
        )
        if pattern:
            require(row["source_step"] == stream[i] + 1, "Source schedule step changed")
        require(
            row["key"] == meta["rows"][order[i]]["key"] and math.isfinite(row["grad"]),
            "Wrong sample key or nonfinite gradient",
        )
        validate_stats(row, cfg["objective"])
    return log


def audit_arm(root, arm, cfg, meta, through, tail_runs):
    summary = []
    pattern = cfg.get("pattern")
    panel = panel_for(meta)
    require(
        all(cfg.get(k) == meta.get(k) for k in ("projection", "unit")), "Dataset or projection changed"
    )
    if meta.get("projection") == "area":
        require(
            cfg["objective"] == "global" and cfg["tune"] == "lora",
            "Area diagnostic used as training supervision",
        )
    augmentation = augmentation_options(meta, cfg.get("augment_probability"))
    require(augmentation_options(cfg) == augmentation, "Changed augmentation policy")
    order, schedule, stream = training_schedule(
        meta["rows"], meta["views"], cfg["steps"], cfg["seed"], pattern, panel=panel, **augmentation
    )
    require(
        schedule_sha(order, schedule, stream, pattern) == cfg["schedule_sha"],
        "Wrong training schedule",
    )
    slots = [
        (r["key"], idx)
        for _, r in validation_rows(meta["rows"], pattern, panel=panel)
        for idx in cfg["validation_indices"]
    ]
    prev = []
    if tail_runs:
        steps = sorted(int(p.name[5:]) for p in (root / arm).glob("step-[0-9]*") if p.is_dir())
        require(
            steps and (root / arm / "latest").read_text().strip() == f"step-{steps[-1]:05}",
            "Latest pointer disagrees with snapshots",
        )
    else:
        steps = snapshot_steps(through)
    start = cfg.get("parent", {}).get("steps", 0)
    if start:
        require(all(i > start for i in steps), "Overlapping parent and child steps")
        with safe_open(root / "features.safetensors", framework="pt") as bank:
            ids = set(bank.get_tensor("row_ids").tolist())
            require(set(order[start:]) <= ids, "Missing continuation visits")
            source = json.loads(bank.metadata()["parent"])
            require(all(cfg["parent"].get(k) == v for k, v in source.items()), "Parent receipt mismatch")
    for step in (start, *steps):
        d = root / arm / f"step-{step:05}"
        if step != start:
            v = audit_snapshot(d, cfg, step)
            log = check_history(d, cfg, step, prev, stream, order, schedule, meta)
            if start and not prev:
                prefix = "".join(json.dumps(r) + "\n" for r in log[:start])
                require(
                    hashlib.sha256(prefix.encode()).hexdigest() == cfg["parent"]["history_sha"],
                    "Changed pre-extension history",
                )
            prev = log
        else:
            v = read(root / arm / ("parent_validation.json" if start else "base.json"))
        require(
            [(r["key"], r["index"]) for r in v["records"]] == slots,
            "Validation examples or noise indices differ",
        )
        for row in v["records"]:
            validate_stats(row, cfg["objective"])
        for k in ["global", "foreground", "background", "objective"]:
            require(
                math.isclose(v["mean"][k], mean(r[k] for r in v["records"]), abs_tol=1e-8),
                "Incorrect validation mean",
            )
        summary.append(dict(arm=arm, step=step, **v["mean"]))
        print(
            arm,
            step,
            " ".join(f"{k}={v['mean'][k]:.6f}" for k in ("global", "foreground", "background")),
            flush=True,
        )
    return summary


def audit(root, pilot, through, tail_runs=None, runs=None):
    info = validate_inputs(root, pilot)
    if not (tail_runs or runs) and any((root / label).exists() for label in CLASSES):
        runs = CLASSES
    panel = tail_runs or runs
    arms = panel or ["lfp", "global"]
    plans = audit_plans(root, arms, through, bool(panel), require_tail=bool(tail_runs))
    a = plans[0]
    meta = read(root / "inputs/views.json")
    summary = []
    patterns = [c.get("pattern") for c in plans]
    if arms == CLASSES:
        require(patterns == CLASSES, "Expected independent weights in target pattern order")
    if any(patterns):
        require(all(patterns), "Cannot mix shared and independent panels")
    lengths = {}
    for arm, cfg in zip(arms, plans):
        report = audit_arm(root, arm, cfg, meta, through, panel)
        lengths[arm] = report[-1]["step"]
        summary.extend(report)
    for k in ["global", "foreground", "background"]:
        for label in set(patterns):
            if "parent" in a:
                # Continued models already differ at their respective parent checkpoints.
                continue
            same = {name for name, p in zip(arms, patterns) if p == label}
            require(
                len({r[k] for r in summary if r["step"] == 0 and r["arm"] in same}) == 1,
                "Paired arms have different initial losses",
            )
    info.update(
        steps_per_arm=lengths if panel else through,
        snapshots=len(summary) - len(arms),
        cache_sha256=a["cache_sha"],
        schedule_sha256=(
            {arm: cfg["schedule_sha"] for arm, cfg in zip(arms, plans)}
            if any(patterns)
            else a["schedule_sha"]
        ),
        init_sha256=a["initial"],
    )
    tag = "tail" if tail_runs else "runs" if runs else str(through)
    with (root / f"validation-{tag}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    atomic_json(root / f"audit-{tag}.json", info)
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--through", type=int, default=FLOW["steps"])
    panels = ap.add_mutually_exclusive_group()
    panels.add_argument("--runs", nargs="+", help="Compare matched adapters at their saved steps")
    panels.add_argument(
        "--tail-runs", nargs="+", help="Compare matched tail runs through their latest checkpoints"
    )
    audit(**vars(ap.parse_args()))
