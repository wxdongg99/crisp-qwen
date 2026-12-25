"""Check the three-arm experiment from archived tables, using the standard library alone."""

import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from itertools import product
from math import sqrt
import sys

ARMS = ("shared", "ema50", "sharedema")
SEEDS = ("73", "101")
CLASSIFIERS = ("0", "1", "7")
PRODUCTS = ("grid", "chewinggum", "leather", "capsule", "carpet", "tile")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def groups(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return d


def check(actual, expected):
    require(abs(actual - float(expected)) < 1e-9, (actual, expected))


def classifier_stats(rows, arms, products, masks, classifiers):
    """Report classifier-seed SD of means and pooled within-bank SD separately."""
    rows = list(rows)
    values = {(r["product"], r["mask"], r["classifier"]): r for r in rows}
    if len(values) != len(rows) or set(values) != set(product(products, masks, classifiers)):
        raise ValueError("Missing or duplicate classifier fit")
    for arm in arms:
        for category in (*products, "all"):
            cats = products if category == "all" else (category,)
            for mask in ("both", *masks):
                selected = masks if mask == "both" else (mask,)
                banks = [
                    [float(values[p, m, s][arm]) for s in classifiers] for p, m in product(cats, selected)
                ]
                by_seed = list(map(mean, zip(*banks)))
                # The residual degrees of freedom are identical for every complete bank.
                within = sqrt(mean(stdev(bank) ** 2 for bank in banks))
                yield dict(
                    product=category,
                    mask=mask,
                    arm=arm,
                    banks=len(banks),
                    n_classifier_seeds=len(by_seed),
                    **dict(zip((f"seed_{s}" for s in classifiers), by_seed)),
                    macro=mean(by_seed),
                    sd=stdev(by_seed),
                    within_bank_sd=within,
                )


def seed_rows(root, hits):
    """Cross-check every classifier score against its per-image counts before aggregation."""
    archived = load(root, "classification/seeds")
    require(len(archived) == len(PRODUCTS) * len(SEEDS) * len(CLASSIFIERS) * 4, "seed rows")
    for window, subset in product(("21-30", "30"), ("full", "strict")):
        panel = [r for r in hits if subset == "full" or r["strict"] == "1"]
        by_fit = groups(panel, lambda r: (r["product"], r["mask"], r["classifier"]))
        rows = [r for r in archived if (r["window"], r["subset"]) == (window, subset)]
        for r in rows:
            values = by_fit[r["product"], r["mask"], r["classifier"]]
            classes = groups(values, lambda v: v["defect"])
            for arm in ARMS:
                field = arm if window == "21-30" else arm + "_last"
                scale = 10 if window == "21-30" else 100
                check(
                    scale * mean(mean(int(v[field]) for v in group) for group in classes.values()), r[arm]
                )
        for summary in classifier_stats(rows, ARMS, PRODUCTS, SEEDS, CLASSIFIERS):
            yield dict(window=window, subset=subset, **summary)


def scores(root):
    hits = load(root, "classification/hits")
    expected = list(seed_rows(root, hits))
    saved = load(root, "classification/seed_stats")
    require(len(saved) == len(expected), "seed summary count")
    for row, ref in zip(saved, expected):
        for k, v in ref.items():
            if isinstance(v, str):
                require(row[k] == v, k)
            else:
                check(v, row[k])
    totals = load(root, "classification/summary")
    details = load(root, "classification/products")
    shifts = load(root, "classification/contrasts")
    require(
        len(hits) == 336 * 6 and len(shifts) == 12 and len(totals) == 12 and len(details) == 72, "counts"
    )
    by_image = groups(hits, lambda r: (r["product"], r["defect"], r["item"]))
    require(len(by_image) == 336 and len({k[:2] for k in by_image}) == 29, "image panel")
    for v in by_image.values():
        require(
            len(v) == 6
            and {(r["mask"], r["classifier"]) for r in v} == {(x, y) for x in SEEDS for y in CLASSIFIERS}
            and len({r["strict"] for r in v}) == 1,
            "pairing",
        )
    for cohort, number in [("full", 336), ("strict", 249)]:
        panel = [r for r in hits if cohort == "full" or r["strict"] == "1"]
        require(len(panel) == 6 * number, cohort)
        g = groups(panel, lambda r: (r["product"], r["defect"]))
        require(len(g) == 29, "labels")
        for window, scale, suffix in [("21-30", 10, ""), ("30", 1, "_last")]:
            summary = {}
            for a in ARMS:
                for r in panel:
                    require(0 <= int(r[a + suffix]) <= scale, "correct counts")

                def macro(seed=None):
                    byclass = {
                        k: 100
                        * mean(int(r[a + suffix]) for r in v if not seed or r["mask"] == seed)
                        / scale
                        for k, v in g.items()
                    }
                    return {c: mean(v for k, v in byclass.items() if k[0] == c) for c in PRODUCTS}

                for name, seed in [("macro", None), ("s73", "73"), ("s101", "101")]:
                    byprod = macro(seed)
                    current = [
                        r for r in details if (r["subset"], r["window"], r["arm"]) == (cohort, window, a)
                    ]
                    require({r["product"] for r in current} == set(PRODUCTS), "product coverage")
                    for row in current:
                        check(byprod[row["product"]], row[name])
                    (row,) = [
                        r for r in totals if (r["subset"], r["window"], r["arm"]) == (cohort, window, a)
                    ]
                    val = mean(byprod.values())
                    check(val, row[name])
                    if seed is None:
                        summary[a] = val
            for r in shifts:
                if (r["subset"], r["window"]) == (cohort, window):
                    check(summary[r["left"]] - summary[r["right"]], r["delta"])
            print("macro recall", cohort, window, *(f"{a}={v:.6f}" for a, v in summary.items()))


def measures(root):
    data = load(root, "shape/by_seed")
    markers = load(root, "shape/summary")
    require(len(data) == 348 and len(markers) == 6, "shape coverage")
    for item in markers:
        sub = [r for r in data if r["arm"] == item["arm"] and r["subset"] == item["subset"]]
        byclass = groups(sub, lambda r: r["group"])
        require(len(sub) == 58 and len(byclass) == 29, "unmatched samples")
        for pair in byclass.values():
            require(
                {r["seed"] for r in pair} == set(SEEDS) and all(int(r["pairs"]) == 31125 for r in pair),
                "shape counts",
            )
        for v in sub:
            check(abs(float(v["diversity"]) - float(v["real_diversity"])), v["diversity_gap"])
        for key in set(item) - {"subset", "arm"}:
            perproduct = [
                mean(
                    mean(float(r[key]) for r in pair)
                    for k, pair in byclass.items()
                    if k.split("/")[0] == p
                )
                for p in PRODUCTS
            ]
            check(mean(perproduct), item[key])
        print(
            "shape",
            item["subset"],
            item["arm"],
            *(f"{k}={float(item[k]):.6f}" for k in ["diversity", "fidelity", "coverage"]),
        )
    panels = load(root, "classification/images")
    require(len(panels) == 58 and sum(int(r["n"]) for r in panels) == 14500, "slot total")
    val = load(root, "validation")
    require(len(val) == 174, "loss coverage")
    for v in val:
        check(mean(float(v["t" + str(k)]) for k in [125, 375, 625, 875]), v["loss"])
    for a in ARMS:
        subset = [r for r in val if r["arm"] == a]
        print(
            "loss",
            a,
            mean(mean(float(x["reduction"]) for x in subset if x["product"] == p) for p in PRODUCTS),
        )


def main(root):
    for k, h in json.loads((root / "checks.json").read_text()).items():
        require(hashlib.sha256((root / k).read_bytes()).hexdigest() == h, k)
    scores(root)
    measures(root)


if __name__ == "__main__":
    if sys.argv[1:] == ["--seed-stats"]:
        folder = Path(__file__).resolve().parent
        stats = list(seed_rows(folder, load(folder, "classification/hits")))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    else:
        main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
