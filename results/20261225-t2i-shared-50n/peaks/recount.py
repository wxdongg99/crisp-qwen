"""Recompute post hoc peaks and compare with the archived primary window. No training."""

from collections import defaultdict
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ARMS = ("shared", "ema50", "sharedema")
PRODS = ("grid", "chewinggum", "capsule", "leather", "carpet", "tile")
MASK = (73, 101)
SEED = (0, 1, 7)
RUNS = set(product(PRODS, MASK, SEED, ARMS))
VIEWS = {
    "peak": ("full", "full"),
    "peak_strict": ("strict", "strict"),
    "separate": ("val", "strict"),
    "window": (None, "full"),
}


def require(cond, where):
    if not cond:
        raise ValueError(where)


def load(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def run_key(row):
    return row["product"], int(row["mask"]), int(row["classifier"]), row["arm"]


def check(x, y):
    require(abs(float(x) - float(y)) < 1.0e-9, (x, y))


def histories():
    banks = defaultdict(dict)
    refs = defaultdict(lambda: [0, 0])
    for v in load("../classification/hits.csv"):
        n = refs[v["product"], v["defect"], int(v["mask"]), int(v["classifier"])]
        n[0] += 1
        n[1] += int(v["strict"])
    for row in load("series.csv"):
        key = run_key(row)
        label = row["label"]
        n, h = int(row["all_n"]), int(row["strict_n"])
        require(refs[key[0], label, key[1], key[2]] == [n, h] and n - h == 3 and h > 0, key)
        full, strict = ([int(k) for k in row[field].split()] for field in ("correct", "strict_correct"))
        require(len(full) == len(strict) == 30 and label not in banks[key], key)
        for w, t in zip(full, strict):
            require(0 <= t <= h and 0 <= w - t <= 3, key)
        banks[key][label] = [(full, n), (strict, h), ([w - t for w, t in zip(full, strict)], 3)]
    require(set(banks) == RUNS, "pairing")
    scores = {}
    for key, labels in banks.items():
        require(len(labels) == (4 if key[0] == "chewinggum" else 5), "class count")
        for split, values in zip(("full", "strict", "val"), zip(*labels.values())):
            counts, sizes = zip(*values)
            scores[key, split, "top1"] = [Fraction(sum(q), sum(sizes)) for q in zip(*counts)]
            scores[key, split, "macro"] = [
                mean(Fraction(x, n) for x, n in zip(q, sizes)) for q in zip(*counts)
            ]
    return scores


def main():
    scores = histories()
    for row in load("../classification/seeds.csv"):
        for arm in ARMS:
            key = (row["product"], int(row["mask"]), int(row["classifier"]), arm)
            curve = scores[key, row["subset"], "macro"]
            check(row[arm], 100 * (mean(curve[20:]) if row["window"] == "21-30" else curve[-1]))
    runs = {}
    for row in load("peaks.csv"):
        key, metric, view = run_key(row), row["metric"], row["view"]
        select, test = VIEWS[view]
        data = scores[key, test, metric]
        if select:
            curve = scores[key, select, metric]
            i = curve.index(max(curve))
            value = data[i]
        else:
            i = -1
            value = mean(data[20:])
        check(row["epoch"], i + 1)
        check(row["score"], 100 * value)
        require((key, metric, view) not in runs, "duplicate run")
        runs[key, metric, view] = float(100 * value)
    require(len(runs) == 108 * 2 * 4, "runs")
    table = load("summary.csv")
    require(
        {(r["arm"], r["metric"], r["view"], r["product"]) for r in table}
        == set(product(ARMS, ("macro", "top1"), VIEWS, (*PRODS, "all")))
        and len(table) == 168,
        "summary",
    )
    for row in table:
        arm, metric, view, p = (row[k] for k in ("arm", "metric", "view", "product"))
        cats = PRODS if p == "all" else [p]

        def score(c, m, k):
            return runs[(c, m, k, arm), metric, view]

        by_seed = [mean(score(c, m, k) for c, m in product(cats, MASK)) for k in SEED]
        for k, x in zip(SEED, by_seed):
            check(row[f"c{k}"], x)
        for m in MASK:
            check(row[f"m{m}"], mean(score(c, m, k) for c, k in product(cats, SEED)))
        check(row["avg"], mean(by_seed))
        check(row["sd"], stdev(by_seed))
        if p == "all":
            print(metric, view, arm, f"{mean(by_seed):.3f} +/- {stdev(by_seed):.3f}")
    for a, t in product(ARMS, ("macro", "top1")):
        panel = [scores[key, "full", t] for key in RUNS if key[3] == a]
        avg = [mean(v) for v in zip(*panel)]
        print(
            a,
            t,
            "common epoch",
            avg.index(max(avg)) + 1,
            round(float(100 * max(avg)), 3),
            "single best",
            float(100 * max(map(max, panel))),
        )


if __name__ == "__main__":
    main()
