"""Measure exact pixel reuse in the recorded steps of an audited independent ZJU run."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from zju_common import digest, hash_bytes, read, require
from zju_pattern import schedule_sha
from zju_protocol import CLASSES


def collisions(visits):
    """Sample two different visits to the same original, weighting each pair equally."""

    def pairs(n):
        return n * (n - 1) // 2

    same = sum(pairs(count) for images in visits.values() for count in images.values())
    total = sum(pairs(sum(images.values())) for images in visits.values())
    return dict(pairs=total, identical=same, fraction=same / total if total else None)


def measure(rows, hashes, history):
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
    return dict(
        visits=sum(sum(counts.values()) for counts in seen.values()),
        distinct_rgb=len({hashes[i] for i in used}),
        augmented_visits=sum(sum(counts.values()) for counts in augmented.values()),
        distinct_augmented_rgb=len({hashes[i] for i in used if rows[i]["view"]}),
        all_pairs=collisions(seen),
        augmented_pairs=collisions(augmented),
    )


def summarize(root):
    path = root / "inputs/views.json"
    meta = read(path)
    npz = path.with_suffix(".npz")
    require(digest(npz) == meta["arrays_sha256"], "Changed training pixels")
    with np.load(npz) as data:
        hashes = [hash_bytes(x) for x in data["target"]]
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

    return measure(meta["rows"], hashes, history())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots", type=Path, nargs="+", help="Training directories containing audit-runs.json"
    )
    print(json.dumps({str(root): summarize(root) for root in parser.parse_args().roots}, indent=2))
