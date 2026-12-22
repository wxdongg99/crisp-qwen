"""Audit mask coverage and held-out classification from saved PNG pairs and final logits."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.evaluation.zju.panels import final_results, test_groups
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.geometry import IMAGE_SIZE
from crisp_qwen.data.spec import REAL_IDS
from crisp_qwen.data.zju.protocol import classifier_run


def masks(folder, hash_key):
    rows = read(folder / "manifest.json")
    require(len({r["key"] for r in rows}) == len(rows), "Duplicate image ID")
    for row in rows:
        with Image.open(folder / "pairs" / row["key"] / "mask.png") as im:
            mask = np.asarray(im.convert("L")) > 0
        require(
            mask.shape == IMAGE_SIZE
            and hash_bytes(mask) == row[hash_key]
            and 0 < mask.sum() == row["area"] < mask.size,
            row["key"],
        )
    return rows


def coverage(bank, real):
    """The interval is descriptive. Its endpoints are computed from the generation bank alone."""
    summary = {}
    for label in CLASSES:
        part = [r for r in bank if r["label"] == label]
        require(part, f"No generated pairs for {label}")
        sizes = [r["area"] for r in part]
        lo, hi = min(sizes), max(sizes)
        summary[label] = dict(
            count=len(part),
            distinct_masks=len({r["mask_sha"] for r in part}),
            backgrounds=dict(Counter(r["base"] for r in part)),
            minimum=lo,
            maximum=hi,
        )
        for split in ("train", "holdout"):
            x = [r["area"] for r in real if r["label"] == label and r["split"] == split]
            summary[label][split] = dict(
                below=sum(n < lo for n in x),
                within=sum(lo <= n <= hi for n in x),
                above=sum(n > hi for n in x),
            )
    return summary


def predictions(root, method, bank, real):
    cls = root / "eval" / method / "cls"
    plan = classifier_run(cls)
    inputs = cls / "inputs" / "manifest.json"
    manifest = read(inputs)
    data = root / "sets" / method / "manifest.json"
    proof = read(cls / "verified.json")
    require(
        method in plan["methods"]
        and proof["source_manifest_sha256"] == digest(inputs)
        and proof["gpu_label_differences"] == 0
        and manifest["bank_sha"] == digest(data),
        "Unverified classifier",
    )

    def signature(rows):
        return [(r["key"], r["label"], r["base_sha"], r["mask_sha"]) for r in rows]

    require(signature(bank) == signature(read(data)), "Different pair bank")
    path = cls / "inputs" / "test_rows.json"
    require(digest(path) == manifest["files"][path.name], "Changed test rows")
    rows = read(path)
    ids = test_groups(rows)["primary"]
    expected = {r["key"]: (r["label"], r["rgb_sha256"]) for r in real if r["split"] == "holdout"}
    require(
        len(ids) == len(expected)
        and {rows[i]["key"]: (rows[i]["label"], rows[i]["sha"]) for i in ids} == expected,
        "Different held-out images",
    )
    out = {}
    for seed in plan["seeds"]:
        run = cls / "runs" / method / str(seed)
        rec = read(run / "result.json")
        require(
            (rec["seed"], rec["method"], rec["input_manifest"]) == (seed, method, digest(inputs)),
            "Mismatched classifier",
        )
        final, _ = final_results(run, rec, rows)
        file = "final_logits.npy" if rec.get("selection") == "best_test" else "logits.npy"
        pred = np.load(run / file, allow_pickle=False).argmax(1)
        out[seed] = dict(
            confusion=final["primary"]["confusion"],
            predicted={rows[i]["key"]: CLASSES[pred[i]] for i in ids},
        )
    return out


def audit(root, methods):
    bank = masks(root / "data", "mask_sha")
    real = masks(root / "pilot/data", "mask_sha256")
    require({r["key"]: r["split"] for r in real} == REAL_IDS, "Changed ZJU splits")
    return dict(
        classes=CLASSES,
        area_unit="pixels",
        shape=IMAGE_SIZE,
        coverage=coverage(bank, real),
        holdout_area={r["key"]: r["area"] for r in real if r["split"] == "holdout"},
        methods={m: predictions(root, m, bank, real) for m in methods},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.methods), indent=2))
