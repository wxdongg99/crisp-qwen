"""Release only matched held-out inputs after the training-only decisions are sealed."""

import argparse
import shutil
from pathlib import Path

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, staged_dir
from research.t2i.t2i_gain_bank import DENSE
from research.t2i.t2i_gain_review import verify as historical, replay, REPLAYS
from research.t2i.t2i_window_controls import control_key
from research.t2i.t2i_window_select import NEW_SEEDS


def inventory(root):
    weights = read(root / "weights.json")
    jobs = [q for q in read(root / "bank/plan.json") if q["dense"]]
    require(
        len(jobs) == 4 and {q["group"] for q in jobs} == set(DENSE) and len(weights) == 8,
        "Changed dense panel",
    )
    result = []
    for seed in NEW_SEEDS:
        for q in jobs:
            name = f"{seed}-{q['index']}"
            result.extend((name, q, s, weights[name][str(s)]) for s in range(200, 1001, 10))
    return result


def release(root, source):
    key = control_key(root)
    require(read(root / "locked/lock.json")["online"], "No dense choices")
    copy_inputs(root, source, key)


def copy_inputs(root, source, key):
    """Release the original dense reference tensors for an already sealed family."""
    old = source / "review/input"
    index = read(old / "index.json")
    require(
        index["seal"] == historical(source)
        and index["seeds"] == list(REPLAYS)
        and digest(root / "bank/plan.json") == digest(source / "bank/plan.json"),
        "Wrong reference panel",
    )
    with staged_dir(root / "review/input") as d:
        records = {}
        for q in read(root / "bank/plan.json"):
            if not q["dense"]:
                continue
            r = index["data"][q["group"]]
            name = r["file"]
            require(
                name == f"{q['index']}.safetensors"
                and len(r["ids"]) == 3
                and set(r["ids"]).isdisjoint(q["ids"]),
                "Overlapping split",
            )
            shutil.copyfile(old / name, d / name)
            require(digest(d / name) == r["sha"], "Changed validation tensor")
            records[q["group"]] = r
        atomic_json(
            d / "index.json", dict(index, parent=digest(old / "index.json"), seal=key, data=records)
        )


def verify_inputs(root):
    return check_inputs(root, control_key(root))


def check_inputs(root, key):
    path = root / "review/input"
    index = read(path / "index.json")
    require(
        index["seal"] == key
        and index["seeds"] == list(REPLAYS)
        and set(index["data"]) == set(DENSE)
        and all(digest(path / r["file"]) == r["sha"] for r in index["data"].values()),
        "Changed references",
    )
    return key


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--model", type=Path)
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("release").add_argument("source", type=Path)
    q = sub.add_parser("score")
    q.add_argument("queue", type=Path)
    q.add_argument("--output", choices=("main", "replica"), default="main")
    a = p.parse_args()
    if a.op == "release":
        release(a.root, a.source)
    else:
        replay(a.root, a.model, a.queue, a.output, verifier=verify_inputs, inventory=inventory)
