"""Evaluate the sealed raw and EMA candidates without loading both into a model at once."""

import argparse
from pathlib import Path

from crisp_qwen.core.io import read, require
from research.t2i.t2i_gain_review import replay, snapshot
from research.t2i.t2i_window_review import copy_inputs, check_inputs
from research.t2i.t2i_isolate_seal import verify, jobs
from research.t2i.t2i_ema_train import budget
from research.t2i.t2i_isolate_rules import START, END, GAP


def check(root):
    return check_inputs(root, verify(root))


def locate(root, name, s):
    if name.endswith("-ema"):
        src = snapshot(root, name[:-4], s)
        return src.parents[2] / "ema" / str(s) / src.name
    return snapshot(root, name, s)


def inventory(root, version=None):
    sealed = read(root / "locked/seal.json")
    ema = sealed["arm"] == "ema"
    table = read(root / "weights.json")
    work = []
    require(len(table) == (16 if ema else 8), "Incomplete selection inventory")
    for name, _, j in jobs(root):
        first, stop = (100, budget(j)) if ema else (START, END)
        for variant, tag in (("raw", name), ("ema", name + "-ema")):
            if (variant == "ema" and not ema) or (version and variant != version):
                continue
            require(
                list(map(int, table[tag])) == list(range(GAP, stop + 1, GAP)), "Non-contiguous trajectory"
            )
            work.extend((tag, j, s, table[tag][str(s)]) for s in range(first, stop + 1, GAP))
    return work


def load_all(root):
    from research.t2i.t2i_gain_score import readouts

    seal = check(root)
    raw, rows, hashes = readouts(root, verifier=check, inventory=lambda p: inventory(p, "raw"))
    for q in rows:
        q["variant"] = "raw"
    if read(root / "locked/seal.json")["arm"] == "ema":
        smooth, extra, meta = readouts(root, verifier=check, inventory=lambda p: inventory(p, "ema"))
        require(raw.keys() == smooth.keys() and hashes.keys().isdisjoint(meta), "Unpaired smoothing")
        for q in extra:
            q["variant"] = "ema"
        rows.extend(extra)
        hashes.update(meta)
    require(
        len(rows) == len(hashes) == len(inventory(root)) and check(root) == seal,
        "Partial post-hoc replay",
    )
    return rows, hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    sub = p.add_subparsers(dest="op", required=True)
    sub.add_parser("release").add_argument("source", type=Path)
    a = sub.add_parser("score")
    a.add_argument("model", type=Path)
    a.add_argument("queue", type=Path)
    a.add_argument("--output", choices=("main", "replica"), default="main")
    x = p.parse_args()
    if x.op == "release":
        copy_inputs(x.root, x.source, verify(x.root))
    else:
        replay(x.root, x.model, x.queue, x.output, verifier=check, inventory=inventory, locate=locate)
