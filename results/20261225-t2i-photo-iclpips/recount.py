"""Recompute the RGB IC-LPIPS report from cluster counts and scores. Python standard library only."""

import csv
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ARMS = ("shared", "ema50", "sharedema")
SEEDS = ("73", "101")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def close(a, b, tol=1.0e-10):
    check(abs(float(a) - float(b)) < tol, (a, b))


def rows(key):
    with (ROOT / (key + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by(key, fields):
    d = defaultdict(list)
    for r in rows(key):
        d[tuple(r[f] for f in fields)].append(r)
    return d


def main():
    for name, h in json.loads((ROOT / "sha256.json").read_text()).items():
        check(sha256((ROOT / name).read_bytes()).hexdigest() == h, name)
    keys = ("group", "arm", "seed")
    bins = by("clusters", keys)
    bank = by("by_seed", keys)
    slots = by("slots", ["group"])
    check(len(slots) == 29 and len(bank) == 174 and bank.keys() == bins.keys(), "panels")
    check(sum(int(r["same_draw"]) for r in rows("slots")) == 6863, "strict pairing")
    per = defaultdict(list)
    total = 0
    for group, a, s in product(slots, ARMS, SEEDS):
        k = group[0], a, s
        (row,) = bank[k]
        parts = bins[k]
        check(
            sum(int(v["n"]) for v in parts) == 250 and len(parts) == int(row["anchors"]), "cluster counts"
        )
        for v in parts:
            n = int(v["n"])
            check(int(v["pairs"]) == n * (n - 1) // 2 and bool(v["ic"]) == (n > 1), "cluster pairs")
        usable = [float(v["ic"]) for v in parts if int(v["n"]) > 1]
        check(len(usable) == int(row["active"]), "valid clusters")
        total += sum(int(r["pairs"]) for r in parts)
        close(mean(usable), row["ic"])
        close(mean(float(row["cap" + str(i)]) for i in (0, 1, 7)), row["cap"])
        check(len(slots[group]) == 250, "missing slot")
        for metric in ("paired", "same_draw"):
            data = [float(x[a]) for x in slots[group] if metric == "paired" or x["same_draw"] == "1"]
            close(mean(data), row[metric], 2.0e-7)
        per[row["product"], a, s].append(row)
    check(total == 2156705 and len(per) == 36, "coverage")
    products = by("products", ["product", "arm"])
    summary = by("summary", ["arm"])
    for a in ARMS:
        (item,) = summary[a,]
        for metric in ["ic", "cap", "fixed", "all_pairs", "base", "paired", "same_draw", "nearest_real"]:
            seeds = defaultdict(list)
            for c in sorted({c for c, _, _ in per}):
                (r,) = products[c, a]
                averages = [mean(float(v[metric]) for v in per[c, a, s]) for s in SEEDS]
                close(mean(averages), r[metric])
                if metric + "_sd" in r:
                    close(stdev(averages), r[metric + "_sd"])
                for s, x in zip(SEEDS, averages):
                    seeds[s].append(x)
            vals = [mean(seeds[s]) for s in SEEDS]
            close(mean(vals), item[metric])
            if metric + "_sd" in item:
                close(stdev(vals), item[metric + "_sd"])
        print(a, f"IC-LPIPS {float(item['ic']):.6f} +/- {float(item['ic_sd']):.6f}")
    print("Verified 43,500 photographs across 174 banks and", total, "within-cluster pairs")


if __name__ == "__main__":
    main()
