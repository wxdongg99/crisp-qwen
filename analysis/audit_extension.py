"""Check each continued LoRA against its parent, fixed stream, optimizer and validation panel."""

import argparse
from pathlib import Path

from crisp_qwen.generation.qwen.augment import augmentation_options
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.views import snapshot_steps, validate_manifest
from crisp_qwen.generation.qwen.batches import schedule_sha, training_schedule
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.generation.qwen.audit import audit_snapshot, check_history
from loss_curves import PROBABILITIES, validation


def check_one(root, views, label, pc):
    parent = root / f"parent{pc}" / label
    folder = root / "runs" / label / f"aug{pc}"
    cfg = read(folder / "config.json")
    prior = read(parent / "config.json")
    origin = cfg["parent"]
    first = prior["steps"]
    last = cfg["steps"]
    require(first < last == views["steps_per_pattern"], "Incomplete budget")
    old = parent / f"step-{first:05}"
    meta = read(root / f"checks/{label}-bank.json")
    require(
        digest(parent / "config.json") == origin["parent_config_sha"]
        and digest(old / "train.jsonl") == origin["history_sha"]
        and digest(old / "state.pt") == origin["state_sha"]
        and digest(old / "validation.json") == origin["validation_sha"]
        and digest(root / "import/reference.safetensors") == origin["reference_sha"]
        and cfg["cache_sha"] == meta["features"]
        and cfg["views_sha"] == meta["new_views"] == digest(root / "master/inputs/views.json"),
        "Broken parent or cache provenance",
    )
    order, ts, stream = training_schedule(
        views["rows"],
        views["views"],
        last,
        cfg["seed"],
        label,
        **augmentation_options(views, cfg["augment_probability"]),
    )
    require(schedule_sha(order, ts, stream, label) == cfg["schedule_sha"], "Wrong schedule")
    expected = {k: v for k, v in cfg.items() if k != "parent"}
    expected.update(
        steps=first,
        views_sha=origin["views_sha"],
        cache_sha=origin["cache_sha"],
        schedule_sha=schedule_sha(order[:first], ts[:first], stream[:first], label),
    )
    require(
        expected == prior and cfg["pattern"] == label and cfg["augment_probability"] == pc / 100,
        "Changed options or history",
    )
    indices = cfg["validation_indices"]
    validation(read(folder / "parent_validation.json"), label, indices)
    history = []
    receipt = []
    for step in [first, *[k for k in snapshot_steps(last) if k > first]]:
        d = old if step == first else folder / f"step-{step:05}"
        v = audit_snapshot(d, prior if step == first else cfg, step)
        validation(v, label, indices)
        history = check_history(d, cfg, step, history, stream, order, ts, views)
        receipt.append(
            dict(
                step=step,
                history_sha=digest(d / "train.jsonl"),
                validation_sha=digest(d / "validation.json"),
            )
        )
    require(
        (folder / "latest").read_text().strip() == d.name
        and read(folder / "result.json")
        == dict(snapshot=d.name, validation_sha=receipt[-1]["validation_sha"]),
        "Invalid final marker",
    )
    print(label, pc, "verified through", last, flush=True)
    return dict(
        pattern=label,
        probability=pc,
        training_steps=len(history),
        augmented_after_parent=sum(views["rows"][row["view"]]["view"] > 0 for row in history[first:]),
        verified=receipt,
    )


def audit(root):
    views = read(root / "master/inputs/views.json")
    validate_manifest(views)
    require(
        digest(root / "master/inputs/views.npz") == views["arrays_sha256"], "Changed candidate pixels"
    )
    result = [check_one(root, views, label, p) for label in CLASSES for p in PROBABILITIES]
    atomic_json(root / "checks/continuation-audit.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    audit(parser.parse_args().root)
