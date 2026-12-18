"""Paired, fixed-epoch comparisons for verified ZJU generator runs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from summarize_zju_mixed import collect
from zju_cls_data import final_results, test_groups
from zju_common import read, require, write_csv
from zju_protocol import CLASSES, HOLDOUT

METRICS = ("accuracy", "macro_f1", "macro_ap", "small_ap", "large_ap", "ap_p", "pro")


def decisions(root, method, seed):
    """Join originals and their filled controls by image ID, not by prediction order."""
    path = root / "eval" / method / "cls"
    run = path / "runs" / method / str(seed)
    rec = read(run / "result.json")
    rows = read(path / "inputs/test_rows.json")
    final, _ = final_results(run, rec, rows)
    tracked = rec.get("selection") == "best_test"
    file = "final_logits.npy" if tracked else "logits.npy"
    pred = np.load(run / file, allow_pickle=False).argmax(1)
    groups = test_groups(rows)

    def by_image(group):
        result = {rows[i]["key"]: (rows[i]["label"], CLASSES[pred[i]]) for i in groups[group]}
        require(len(result) == len(groups[group]) == HOLDOUT, "Missing or duplicate control")
        return result

    real, filled, normal = [by_image(g) for g in ("primary", "filled", "normal")]
    require(
        real.keys() == filled.keys() and all(real[k][0] == filled[k][0] for k in real),
        "Unpaired fill controls",
    )
    correct = {k: y == p for k, (y, p) in real.items()}
    require(sum(correct.values()) == final["primary"]["correct"], "Changed holdout predictions")
    control = dict(
        method=method,
        seed=seed,
        n=HOLDOUT,
        correct=sum(correct.values()),
        unchanged=sum(real[k][1] == filled[k][1] for k in real),
        filled_correct=sum(y == p for y, p in filled.values()),
        normal_correct=sum(y == p for y, p in normal.values()),
    )
    return control, correct


def difference(left, right, after, before):
    require(
        left["seed"] == right["seed"]
        and left["images"] == right["images"] == len(after)
        and after.keys() == before.keys(),
        "Unpaired seed or images",
    )
    gained = sum(after[k] and not before[k] for k in after)
    lost = sum(before[k] and not after[k] for k in after)
    require(gained - lost == left["correct"] - right["correct"], "Incorrect transition counts")
    return dict(
        left=left["method"],
        right=right["method"],
        seed=left["seed"],
        n=len(after),
        gained=gained,
        lost=lost,
        delta_correct=gained - lost,
        **{f"delta_{k}_pp": 100 * (left[k] - right[k]) for k in METRICS},
    )


def compare(root, methods, out):
    require(len(set(methods)) == len(methods) >= 2, "Expected different generators")
    rows = collect(root, methods)
    index = {(r["method"], r["seed"]): r for r in rows if r["method"] in methods}
    seeds = sorted({s for _, s in index})
    require(len(index) == len(seeds) * len(methods), "Incomplete seed panel")
    controls = []
    predictions = {}
    for (method, seed), row in index.items():
        control, pred = decisions(root, method, seed)
        require(control["correct"] == row["correct"], "Wrong holdout")
        controls.append(control)
        predictions[method, seed] = pred
    deltas = []
    for right, left in combinations(methods, 2):
        for seed in seeds:
            a, b = (left, seed), (right, seed)
            deltas.append(difference(index[a], index[b], predictions[a], predictions[b]))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "differences.csv", deltas)
    write_csv(out / "controls.csv", controls)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["ldm", "lora", "shared8k", "pattern_lora"],
        help="Every later method is compared to each earlier one.",
    )
    args = ap.parse_args()
    compare(args.root, args.methods, args.out)
