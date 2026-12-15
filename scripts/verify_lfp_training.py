"""Audit LFP and whole-image ablations against the cached views and FP32 resume snapshots."""

import argparse
import csv
import json
import math
import hashlib
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from zju_lfp import digest, examples, make_order, reduce_mask


def read(p):
    return json.loads(p.read_text())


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
    n = 24 * meta["views"]
    assert len(rows) == len(images) == n + 12 and n > 0
    assert np.array_equal(reduce_mask(torch.from_numpy(data["lfp32"][:, None])).numpy(), area)
    with safe_open(root / "features.safetensors", framework="pt") as f:
        assert f.metadata()["views_sha"] == digest(src / "views.json")
        assert np.array_equal(f.get_tensor("mask").numpy(), area)
        assert list(f.get_slice("target").get_shape()) == [n + 12, 256, 64]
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
        validation=12,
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
    adapter = folder / "pytorch_lora_weights.safetensors"
    assert digest(adapter) == v["adapter_sha"] and digest(folder / "state.pt") == v["state_sha"]
    state = torch.load(folder / "state.pt", map_location="cpu", weights_only=True)
    assert state["step"] == step and state["config"] == config
    assert "cuda_rng" in state and "torch_rng" in state
    layers = load_file(str(adapter))
    assert len(layers) == len(state["trainable"]) == len(state["optimizer"]["state"]) == 256
    for key, param in state["trainable"].items():
        assert torch.isfinite(param).all() and param.dtype == torch.float32
        assert param.count_nonzero()
        exported = layers["transformer." + key.replace(".default.weight", ".weight")]
        assert torch.equal(exported, param.bfloat16())
    groups = state["optimizer"]["param_groups"]
    assert (
        len(groups) == 1 and groups[0]["lr"] == config["lr"] and groups[0]["weight_decay"] == config["wd"]
    )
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


def audit(root, pilot, through):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    info = validate_inputs(root, pilot)
    plans = [read(root / arm / "config.json") for arm in ["lfp", "global"]]
    a, b = plans
    assert a["objective"] == "lfp" and b["objective"] == "global"
    assert {**a, "objective": "global"} == b and not a["smoke"]
    assert a["steps"] == 8000 and through in [120, *range(1000, 8001, 1000)]
    assert a["cache_sha"] == digest(root / "features.safetensors")
    assert a["views_sha"] == digest(root / "inputs/views.json")
    meta = read(root / "inputs/views.json")
    order = make_order(24, meta["views"], a["steps"], a["seed"])
    schedule = torch.randint(
        1000, (a["steps"],), generator=torch.Generator().manual_seed(a["seed"] + 1)
    ).tolist()
    slots = [
        (r["key"], idx) for r in meta["rows"] if r["split"] == "val" for idx in a["validation_indices"]
    ]
    summary = []
    for arm, cfg in zip(["lfp", "global"], plans):
        prev = []
        for step in (0, 120, *range(1000, through + 1, 1000)):
            d = root / arm / f"step-{step:05}"
            if step:
                v = audit_snapshot(d, cfg, step)
                log = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
                assert log[: len(prev)] == prev and len(log) == step
                for i in range(len(prev), len(log)):
                    row = log[i]
                    assert row["step"] == i + 1 and row["view"] == order[i] and row["index"] == schedule[i]
                    assert row["key"] == meta["rows"][order[i]]["key"] and math.isfinite(row["grad"])
                    validate_stats(row, arm)
                prev = log
            else:
                v = read(root / arm / "base.json")
            assert [(r["key"], r["index"]) for r in v["records"]] == slots and len(slots) == 48
            for row in v["records"]:
                validate_stats(row, arm)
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
        assert summary[0][k] == summary[len(summary) // 2][k]
    info.update(
        steps_per_arm=through,
        snapshots=len(summary) - 2,
        cache_sha256=a["cache_sha"],
        schedule_sha256=a["schedule_sha"],
        init_sha256=a["initial"],
    )
    with (root / f"validation-{through}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (root / f"audit-{through}.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--through", type=int, default=8000)
    audit(**vars(ap.parse_args()))
