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

from zju_common import atomic_json, digest, read
from zju_compact import DELTA, FORMAT, linear_matrix
from zju_lfp import FLOW, examples, reduce_mask, snapshot_steps, validate_views
from zju_pattern import schedule_sha, training_schedule, validation_rows
from zju_protocol import LATENT_CHANNELS, TAIL_COUNT, TARGET_TOKENS, VALIDATION
from zju_tail import PROMPT, WEIGHTS


def validate_inputs(root, pilot):
    src = root / "inputs"
    meta = read(src / "views.json")
    assert digest(pilot / "data/manifest.json") == meta["source_sha256"]
    assert digest(src / "views.npz") == meta["arrays_sha256"]
    data = np.load(src / "views.npz")
    mask = data["mask"]
    images = data["target"]
    area = data["coverage"]
    rows = meta["rows"]
    n = validate_views(rows, meta["views"])
    assert len(rows) == len(images) == n + VALIDATION and n > 0
    assert np.array_equal(reduce_mask(torch.from_numpy(data["lfp32"][:, None])).numpy(), area)
    with safe_open(root / "features.safetensors", framework="pt") as f:
        assert f.metadata()["views_sha"] == digest(src / "views.json")
        assert np.array_equal(f.get_tensor("mask").numpy(), area)
        assert list(f.get_slice("target").get_shape()) == [n + VALIDATION, TARGET_TOKENS, LATENT_CHANNELS]
    for j, (x, m, r) in enumerate(examples(pilot / "data", meta["views"], meta["seed"])):
        assert np.array_equal(images[j], x) and np.array_equal(mask[j], m)
        assert all(r[k] == rows[j][k] for k in ("key", "view", "caption", "split"))
        assert int(m.sum()) == rows[j]["raw"] and (m.mean() > 0.2) == rows[j]["bilinear"]
    heldout = [r for r in read(pilot / "data/manifest.json") if r["split"] != "train"]
    for arrays, key in ((images, "rgb_sha256"), (mask, "mask_sha256")):
        unseen = {r[key] for r in heldout}
        train = {hashlib.sha256(x.tobytes()).hexdigest() for x in arrays[:n]}
        assert train.isdisjoint(unseen)
    counts = mask.reshape(-1, 16, 16, 16, 16).sum((2, 4)).reshape(-1, 256)
    recall = ((area > 0) * counts).sum(1) / counts.sum(1)
    assert (recall > 0).all() and (area.mean(1) < 1).all()
    return dict(
        training=n,
        validation=VALIDATION,
        unique_training=len({im.tobytes() for im in images[:n]}),
        fallback=sum(r["bilinear"] for r in rows[:n]),
        empty=int((area.sum(1) == 0).sum()),
        median_fraction=float(np.median(area[:n].mean(1))),
        min_recall=float(recall[:n].min()),
        full_coverage=int((recall[:n] == 1).sum()),
        median_recall=float(np.median(recall[:n])),
    )


def audit_snapshot(folder, config, step):
    v = read(folder / "validation.json")
    assert v["step"] == step == v["history_length"]
    tail = config.get("tune") == "tail"
    compact = config.get("storage") == "compact"
    adapter = folder / (DELTA if compact else WEIGHTS if tail else "pytorch_lora_weights.safetensors")
    assert digest(adapter) == v["adapter_sha"]
    state_file = folder / ("resume.pt" if compact else "state.pt")
    exported = load_file(str(adapter))
    if compact:
        assert v["run_id"] == config["run_id"] and v["pattern"] == config.get("pattern")
        with safe_open(adapter, framework="pt") as f:
            assert f.metadata() == {"format": FORMAT, "initial": config["initial"]}
        assert sum(map(linear_matrix, exported)) == 7 * TAIL_COUNT
        assert all(x.dtype == torch.uint8 and x.numel() for k, x in exported.items() if linear_matrix(k))
        if (folder.parent / "latest").read_text().strip() != folder.name:
            assert not state_file.exists(), "Old resume not retired"
            return v["metrics"]
    assert digest(state_file) == v["state_sha"]
    state = torch.load(state_file, map_location="cpu", weights_only=True, mmap=True)
    assert state["step"] == step and state["config"] == config
    assert "cuda_rng" in state and "torch_rng" in state
    layers = state["trainable"] if compact else exported
    groups = state["optimizer"]["param_groups"]
    if tail:
        assert len(config["blocks"]) == TAIL_COUNT and config["optimizer"] == "AdamW"
        if compact:
            assert layers.keys() == exported.keys()
            assert all(torch.equal(x, layers[k]) for k, x in exported.items() if not linear_matrix(k))
        else:
            assert state["trainable"] is None
        projection = "lfp_projection.weight"
        assert (projection in layers) == config["spatial"]
        if config["spatial"]:
            assert math.isclose(
                layers[projection].square().mean().sqrt().item(), v["projection_rms"], rel_tol=1e-5
            )
        assert all(
            k == projection or k.startswith(tuple(f"transformer_blocks.{i}." for i in config["blocks"]))
            for k in layers
        )
        assert len(layers) == len(state["optimizer"]["state"]) == 9 * TAIL_COUNT + int(config["spatial"])
        for block in config["blocks"]:
            prefix = f"transformer_blocks.{block}."
            assert len([k for k in layers if k.startswith(prefix)]) == 9
        assert sorted(tuple(p.shape) for p in layers.values()) == sorted(
            tuple(s["exp_avg"].shape) for s in state["optimizer"]["state"].values()
        )
        assert all(p.dtype == torch.float32 and p.isfinite().all() for p in layers.values())
        expected = [(config["lr"], len(layers))]
        if "projection_lr" in config:
            expected = [(config["lr"], len(layers) - 1), (config["projection_lr"], 1)]
        assert [(g["lr"], len(g["params"])) for g in groups] == expected
    else:
        assert len(layers) == len(state["trainable"]) == len(state["optimizer"]["state"]) == 256
        for key, param in state["trainable"].items():
            assert torch.isfinite(param).all() and param.dtype == torch.float32
            assert param.count_nonzero()
            exported = layers["transformer." + key.replace(".default.weight", ".weight")]
            assert torch.equal(exported, param.bfloat16())
        assert len(groups) == 1 and groups[0]["lr"] == config["lr"]
    assert all(g["weight_decay"] == config["wd"] for g in groups)
    if config["optimizer"] == "Muon":
        assert all(groups[0][key] == value for key, value in config["muon"].items())
    else:
        assert config["optimizer"] == "AdamW"
    for entry in state["optimizer"]["state"].values():
        assert int(entry["step"]) == step
        if config["optimizer"] == "Muon":
            momentum = entry["momentum_buffer"]
            assert momentum.dtype == torch.float32 and torch.isfinite(momentum).all()
            assert momentum.shape in ((4096, 8), (8, 4096))
        else:
            assert torch.isfinite(entry["exp_avg"]).all() and torch.isfinite(entry["exp_avg_sq"]).all()
    return v["metrics"]


def validate_stats(row, arm):
    assert all(math.isfinite(row[k]) for k in ["global", "foreground", "background", "objective"])
    assert math.isclose(
        row["objective"],
        row["global"] if arm == "global" else 0.5 * (row["foreground"] + row["background"]),
        rel_tol=1e-6,
        abs_tol=1e-9,
    )


def audit(root, pilot, through, tail_runs=None):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    info = validate_inputs(root, pilot)
    arms = tail_runs or ["lfp", "global"]
    plans = [read(root / arm / "config.json") for arm in arms]
    a = plans[0]
    if tail_runs:
        assert len(set(arms)) == len(arms)
        for cfg in plans:
            assert cfg["tune"] == "tail" and cfg["prompt"] == PROMPT and not cfg["smoke"]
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
                assert cfg[key] == a[key], f"Mismatched {key}"
    else:
        b = plans[1]
        assert a["objective"] == "lfp" and b["objective"] == "global"
        assert {**a, "objective": "global"} == b and not a["smoke"]
        assert through in snapshot_steps(a["steps"])
    assert a["cache_sha"] == digest(root / "features.safetensors")
    assert a["views_sha"] == digest(root / "inputs/views.json")
    meta = read(root / "inputs/views.json")
    summary = []
    patterns = [c.get("pattern") for c in plans]
    if any(patterns):
        assert all(patterns), "Cannot mix shared and independent panels"
    lengths = {}
    for arm, cfg in zip(arms, plans):
        pattern = cfg.get("pattern")
        order, schedule, stream = training_schedule(
            meta["rows"], meta["views"], cfg["steps"], cfg["seed"], pattern
        )
        assert schedule_sha(order, schedule, stream, pattern) == cfg["schedule_sha"]
        slots = [
            (r["key"], idx)
            for _, r in validation_rows(meta["rows"], pattern)
            for idx in cfg["validation_indices"]
        ]
        prev = []
        if tail_runs:
            steps = sorted(int(p.name[5:]) for p in (root / arm).glob("step-[0-9]*") if p.is_dir())
            assert steps and (root / arm / "latest").read_text().strip() == f"step-{steps[-1]:05}"
        else:
            steps = snapshot_steps(through)
        lengths[arm] = steps[-1]
        for step in (0, *steps):
            d = root / arm / f"step-{step:05}"
            if step:
                v = audit_snapshot(d, cfg, step)
                log = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
                assert log[: len(prev)] == prev and len(log) == step
                for i in range(len(prev), len(log)):
                    row = log[i]
                    assert (
                        row["step"] == i + 1 and row["view"] == order[i] and row["index"] == schedule[i]
                    )
                    if pattern:
                        assert row["source_step"] == stream[i] + 1
                    assert row["key"] == meta["rows"][order[i]]["key"] and math.isfinite(row["grad"])
                    validate_stats(row, cfg["objective"])
                prev = log
            else:
                v = read(root / arm / "base.json")
            assert [(r["key"], r["index"]) for r in v["records"]] == slots
            for row in v["records"]:
                validate_stats(row, cfg["objective"])
            for k in ["global", "foreground", "background", "objective"]:
                assert math.isclose(v["mean"][k], mean(r[k] for r in v["records"]), abs_tol=1e-8)
            summary.append(dict(arm=arm, step=step, **v["mean"]))
            print(
                arm,
                step,
                " ".join(f'{k}={v["mean"][k]:.6f}' for k in ("global", "foreground", "background")),
                flush=True,
            )
    for k in ["global", "foreground", "background"]:
        for label in set(patterns):
            same = {name for name, p in zip(arms, patterns) if p == label}
            assert len({r[k] for r in summary if r["step"] == 0 and r["arm"] in same}) == 1
    info.update(
        steps_per_arm=lengths if tail_runs else through,
        snapshots=len(summary) - len(arms),
        cache_sha256=a["cache_sha"],
        schedule_sha256=(
            {arm: cfg["schedule_sha"] for arm, cfg in zip(arms, plans)}
            if any(patterns)
            else a["schedule_sha"]
        ),
        init_sha256=a["initial"],
    )
    tag = "tail" if tail_runs else str(through)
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
    ap.add_argument(
        "--tail-runs", nargs="+", help="Compare matched tail runs through their latest checkpoints"
    )
    audit(**vars(ap.parse_args()))
