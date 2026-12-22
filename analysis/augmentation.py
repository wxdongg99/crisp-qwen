"""Measure pixel reuse and similarity to the original training images in the recorded steps of an audited independent ZJU run."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require
from crisp_qwen.generation.qwen.batches import schedule_sha
from crisp_qwen.data.zju.cohort_ids import CLASSES


def collisions(visits):
    """Sample two different visits to the same original, weighting each pair equally."""

    def pairs(n):
        return n * (n - 1) // 2

    same = sum(pairs(count) for images in visits.values() for count in images.values())
    total = sum(pairs(sum(images.values())) for images in visits.values())
    return dict(pairs=total, identical=same, fraction=same / total if total else None)


def similarity(rows, images, used, threshold=0.95):
    """Compare each used augmentation slot once. NCC discounts a uniform brightness offset."""
    require(-1 <= threshold <= 1, "Invalid correlation threshold")
    originals = {r["key"]: i for i, r in enumerate(rows) if r["split"] == "train" and not r["view"]}
    tally = dict(slots=0, threshold=threshold, at_or_above=0, undefined=0)
    nearest = None

    def gray(i):
        return images[i].mean(axis=2, dtype=np.float32)

    gray_sources = {k: gray(i) for k, i in originals.items()}
    for i in sorted(used):
        row = rows[i]
        if not row["view"]:
            continue
        tally["slots"] += 1
        x, y = gray_sources[row["key"]], gray(i)
        a, b = x - x.mean(), y - y.mean()
        den = float(np.sqrt((a * a).mean() * (b * b).mean()))
        if not den:
            tally["undefined"] += 1
            continue
        ncc = float(np.clip((a * b).mean() / den, -1, 1))
        tally["at_or_above"] += int(ncc >= threshold)
        if nearest is None or ncc > nearest["ncc"]:
            nearest = dict(key=row["key"], slot=i, ncc=ncc, gray_mae=float(abs(x - y).mean()))
    return dict(tally, nearest=nearest)


def measure(rows, hashes, history, images=None):
    seen = defaultdict(Counter)
    augmented = defaultdict(Counter)
    used = set()
    for record in history:
        i, key = record["view"], record["key"]
        require(
            0 <= i < len(rows) and rows[i]["key"] == key and rows[i]["split"] == "train",
            "Invalid logged training view",
        )
        used.add(i)
        seen[key][hashes[i]] += 1
        if rows[i]["view"]:
            augmented[key][hashes[i]] += 1
    result = dict(
        visits=sum(sum(counts.values()) for counts in seen.values()),
        distinct_rgb=len({hashes[i] for i in used}),
        augmented_visits=sum(sum(counts.values()) for counts in augmented.values()),
        distinct_augmented_rgb=len({hashes[i] for i in used if rows[i]["view"]}),
        all_pairs=collisions(seen),
        augmented_pairs=collisions(augmented),
    )
    if images is not None:
        result["similarity"] = similarity(rows, images, used)
    return result


def summarize(root, *, near=False):
    path = root / "inputs/views.json"
    meta = read(path)
    npz = path.with_suffix(".npz")
    require(digest(npz) == meta["arrays_sha256"], "Changed training pixels")
    with np.load(npz) as data:
        images = data["target"]
        hashes = [hash_bytes(x) for x in images]
        if not near:
            images = None
    require(len(hashes) == len(meta["rows"]), "Changed view count")
    audit = read(root / "audit-runs.json")
    manifest_sha = digest(path)

    def history():
        for label in CLASSES:
            folder = root / label
            cfg = read(folder / "config.json")
            require(
                cfg["pattern"] == label
                and cfg["views_sha"] == manifest_sha
                and cfg["schedule_sha"] == audit["schedule_sha256"][label],
                "Unverified training schedule",
            )
            step = audit["steps_per_arm"][label]
            tag = f"step-{step:05}"
            require(
                (folder / "latest").read_text().strip() == tag,
                "Re-run verify_lfp_training.py for the latest weights",
            )
            records = list(map(json.loads, (folder / tag / "train.jsonl").read_text().splitlines()))
            require(len(records) == step, "Training history length changed")
            actual = schedule_sha(
                [r["view"] for r in records],
                [r["index"] for r in records],
                [r["source_step"] - 1 for r in records],
                label,
            )
            require(actual == cfg["schedule_sha"], "Training history changed")
            yield from records

    return measure(meta["rows"], hashes, history(), images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", type=Path, nargs="+", help="Training directories containing audit-runs.json"
    )
    parser.add_argument(
        "--near",
        action="store_true",
        help="Report used augmented slots with grayscale NCC >= 0.95 and the closest source pair.",
    )
    args = parser.parse_args()
    print(json.dumps({str(root): summarize(root, near=args.near) for root in args.roots}, indent=2))
