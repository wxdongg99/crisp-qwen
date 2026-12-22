"""Audit shared LoRA against joint token or private adapter checkpoints under the same input and noise schedule."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from safetensors.torch import load_file

from analysis.cache_pair import FIELDS, check_cache_pair, history, slots
from crisp_qwen.core.io import atomic_json, atomic_text, read, require, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.joint import TOKENS
from crisp_qwen.generation.qwen.views import snapshot_steps
from crisp_qwen.data.zju.cohort_ids import CLASSES


def loss_page(out, scores, shared, joint, gallery, *, comparison):
    from loss_curves import WINDOW, average, panel, standalone, attach

    data = []
    for kind, records in (("shared", shared), ("joint", joint)):
        for r in scores:
            data.append(
                dict(
                    split="validation",
                    step=r["step"],
                    method=kind,
                    pattern=r["pattern"],
                    **{f: r[kind + "_" + f] for f in FIELDS},
                )
            )
        for j in range(WINDOW, len(records) + 1, WINDOW):
            block = records[j - WINDOW : j]
            for label in [None, *CLASSES]:
                chosen = [v for v in block if label is None or v["key"].startswith(label + "_")]
                require(chosen, "Missing pattern in training window")
                data.append(
                    dict(split="training", step=j, method=kind, pattern=label or "all", **average(chosen))
                )
    write_csv(out / "loss.csv", data)
    fragment = panel(data, comparison=comparison)
    atomic_text(out / "LOSS.html", standalone(fragment))
    if gallery:
        require(
            gallery.resolve() != (out / "GALLERY.html").resolve(), "Keep the unmodified gallery source"
        )
        atomic_text(out / "GALLERY.html", attach(gallery.read_text(), fragment, first=True))


def checkpoint_info(path, receipt, routed):
    if routed:
        from crisp_qwen.generation.adapters.routed import SharedPrivateLoRA

        info = SharedPrivateLoRA.extra_receipt(path)
        require(info["private_sha"] == receipt["private_sha"], "Changed private branch")
        require(
            digest(path / SharedPrivateLoRA.filename) == receipt["adapter_sha"], "Changed shared branch"
        )
        return dict(step=receipt["step"], shared_sha=receipt["adapter_sha"], **info)
    require(receipt["token_sha"] == digest(path / TOKENS), "Changed token checkpoint")
    tokens = load_file(str(path / TOKENS))
    require(set(tokens) == set(CLASSES), "Unpaired fabric tokens")
    distance = min(
        float((t - u).norm()) for name, t in tokens.items() for key, u in tokens.items() if name < key
    )
    require(distance > 0, "Fabric tokens did not separate")
    return dict(
        step=receipt["step"],
        sha256=receipt["token_sha"],
        norm={name: float(t.norm()) for name, t in tokens.items()},
        min_pair_distance=distance,
    )


def compare(shared, joint, out, through=None, *, plot=False, gallery=None):
    baseline = read(shared / "config.json")
    cfg = read(joint / "config.json")
    require(
        cfg.get("tune") in ("lora_tokens", "lora_routed")
        and baseline.get("tune", "lora") == "lora"
        and not cfg.get("pattern")
        and not baseline.get("pattern"),
        "Expected two shared LoRA runs",
    )
    for field in (
        "steps",
        "lr",
        "seed",
        "rank",
        "alpha",
        "optimizer",
        "wd",
        "objective",
        "model",
        "views_sha",
        "schedule_sha",
        "noise",
        "validation_indices",
        "torch_version",
        "eager",
        "smoke",
    ):
        require(cfg[field] == baseline[field], f"Changed training option {field}")
    require(
        cfg["lora_initial"] == baseline["initial"] and not cfg["smoke"], "Changed LoRA initialization"
    )
    cache = check_cache_pair(
        shared.parent / "features.safetensors",
        joint.parent / "features.safetensors",
        baseline["cache_sha"],
        cfg["cache_sha"],
    )
    end = through or cfg["steps"]
    require(end in snapshot_steps(cfg["steps"]), "Not a scheduled checkpoint")
    a, b = [history(folder / f"step-{end:05}") for folder in (shared, joint)]
    require(
        len(a) == len(b) == end
        and all(all(x[k] == y[k] for k in ("step", "view", "key", "index")) for x, y in zip(a, b)),
        "Changed sample, augmentation or timestep",
    )
    require(read(shared / "base.json") == read(joint / "base.json"), "Initial predictions changed")
    rows = []
    checks = []
    routed = cfg["tune"] == "lora_routed"
    for step in [0, *snapshot_steps(end)]:
        old, new = shared / f"step-{step:05}", joint / f"step-{step:05}"
        if step:
            entries = [read(f / "validation.json") for f in (old, new)]
            left, right = (r["metrics"] for r in entries)
            checks.append(checkpoint_info(new, entries[1], routed))
        else:
            left, right = read(shared / "base.json"), read(joint / "base.json")
        for pattern in [None, *CLASSES]:
            x, y = slots(left, pattern), slots(right, pattern)
            require(x.keys() == y.keys(), "Different validation keys")
            entry = dict(step=step, pattern=pattern or "all", draws=len(x))
            for metric in FIELDS:
                entry["shared_" + metric] = mean(t[metric] for t in x.values())
                entry["joint_" + metric] = mean(t[metric] for t in y.values())
            rows.append(entry)
    details = (
        dict(private_rank=cfg["private_rank"], private_alpha=cfg["private_alpha"])
        if routed
        else dict(token_id=cfg["fabric_token_id"], token_scalars=cfg["token_dim"] * len(CLASSES))
    )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "trajectory.csv", rows)
    atomic_json(
        out / "training.json",
        dict(
            cache=cache,
            paired_steps=end,
            initial=cfg["lora_initial"],
            schedule_sha=cfg["schedule_sha"],
            **details,
            visits=Counter(r["key"].split("_", 1)[0] for r in b),
            checkpoints=checks,
        ),
    )
    if plot or gallery:
        require(end >= 2000, "Provide at least two 1k intervals to plot")
        loss_page(out, rows, a, b, gallery, comparison="routed" if routed else "method")
    print("Verified", end, "paired steps and", len(checks), "checkpoints")
    for r in rows:
        if r["pattern"] == "all":
            print(r["step"], r["shared_global"], r["joint_global"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shared", "joint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--through", type=int)
    parser.add_argument(
        "--plot", action="store_true", help="Write an offline training and validation loss chart"
    )
    parser.add_argument("--gallery", type=Path, help="Also embed the chart in a copy of this gallery")
    compare(**vars(parser.parse_args()))
