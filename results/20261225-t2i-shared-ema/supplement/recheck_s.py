"""Recompute classification contrasts directly from paired correct counts (Python standard library)."""

import csv
from statistics import mean
from pathlib import Path
from collections import defaultdict
import sys


def check(value, message):
    if not value:
        raise ValueError(message)


def load(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(root):
    data = load(root, "hits")
    expected = load(root, "summary")
    check(len(data) == 2016 and sum(int(r["strict"]) for r in data) == 1494, "wrong panel")
    check(
        len({tuple(r[v] for v in ["product", "defect", "item", "mask", "classifier"]) for r in data})
        == len(data),
        "duplicate",
    )
    check(len(expected) == 4, "expected 4 comparisons")
    for ref in expected:
        subset = ref["subset"]
        window = ref["window"]
        suffix = "" if window == "21-30" else "_last"
        den = 10 if not suffix else 1
        groups = defaultdict(list)
        for r in data:
            if subset == "strict" and r["strict"] == "0":
                continue
            groups[r["product"], r["defect"]].append(r)
        check(len(groups) == 29, "missing group")
        result = {}
        for a in ["ema", "control", "archived"]:
            current = {}
            for key, rows in groups.items():
                check(all(0 <= int(x[a + suffix]) <= den for x in rows), "hit count")
                cells = defaultdict(list)
                for x in rows:
                    cells[x["mask"], x["classifier"]].append(int(x[a + suffix]))
                check(
                    len(cells) == 6 and len({len(v) for v in cells.values()}) == 1,
                    "imbalanced panel",
                )
                current[key] = mean(mean(v) for v in cells.values()) * 100 / den
            result[a] = current

        def macro(d):
            by_product = defaultdict(list)
            for (p, c), x in d.items():
                by_product[p].append(x)
            return mean(mean(v) for v in by_product.values())

        diffs = {k: x - result["control"][k] for k, x in result["ema"].items()}
        value = macro(diffs)
        check(
            abs(value - float(ref["delta"])) < 1e-9
            and abs(macro(result["ema"]) - float(ref["sharedema"])) < 1e-9,
            "different estimate",
        )
        omit = {k: macro({a: b for a, b in diffs.items() if a != k}) for k in diffs}
        products = {k[0] for k in diffs}
        no_product = [macro({a: b for a, b in diffs.items() if a[0] != p}) for p in products]
        print(
            window,
            subset,
            "control / EMA / previous",
            *[round(macro(result[k]), 5) for k in ["control", "ema", "archived"]],
        )
        print(
            "  delta, omit grid/glue, range omitting any one defect, range omitting any one product",
            *[
                round(x, 5)
                for x in [
                    value,
                    omit["grid", "glue"],
                    min(omit.values()),
                    max(omit.values()),
                    min(no_product),
                    max(no_product),
                ]
            ],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
