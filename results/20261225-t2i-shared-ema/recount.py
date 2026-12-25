"""Independently recompute the paired gate with the standard library, optionally from raw loss records."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

SIZES = {
    "grid": 17,
    "chewinggum": 18,
    "carpet": 27,
    "tile": 27,
    "leather": 29,
    "capsule": 34,
}
SEEDS = (73, 101)
TIMES = (875, 625, 375, 125)


def check(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def read(f):
    return json.loads(f.read_text())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def raw_score(d, r):
    files = list(d.glob(r["tag"] + "_?*_" + r["variant"] + "/" + r["step"] + ".json"))
    candidates = [f for f in files if read(f)["identity"]["group"] == r["group"]]
    check(len(candidates) == 1, r)
    f = candidates[0]
    check(digest(f) == r["ref"], f)
    z = read(f)
    ident = z["identity"]
    check(
        ident["weight"] == r["weight"]
        and ident["times"] == list(TIMES)
        and ident["seeds"] == [600000, 610000, 620000, 630000]
        and ident["step"] == int(r["step"]),
        f,
    )
    blocks = z["loss"]
    check(len(blocks) == 4 and all(len(block) == 3 for block in blocks), f)
    draws = [v for block in blocks for v in block]
    check(all(len(v) == 4 and all(0 < x < math.inf for x in v) for v in draws), f)
    for t, values in zip(TIMES, zip(*draws)):
        check(abs(mean(values) - float(r["t" + str(t)])) < 1e-11, f)
    return mean([mean(v) for v in draws])


def recount(d, study=None):
    gate = read(d / "gate.json")
    for name, h in gate["files"].items():
        check(digest(d / name) == h, name)
    with (d / "loss.csv").open() as f:
        records = list(csv.DictReader(f))
    keys = {}
    for r in records:
        product, g = r["group"].split("/")
        tag = r["tag"]
        check(tag in [f"{product}-{s}" for s in SEEDS], tag)
        key = (tag, g, r["variant"], int(r["step"]))
        check(key not in keys, key)
        value = float(r["loss"])
        if study:
            orig = raw_score(study / "validation/curve" / tag, r)
            check(abs(value - orig) < 1e-11, key)
            value = orig
        check(abs(value - mean(float(r["t" + str(t)]) for t in TIMES)) < 1e-11, key)
        keys[key] = value
    by_product = {}
    archive = {}
    best = []
    all_groups = set()
    for p, n in SIZES.items():
        gains = []
        old_gains = []
        for seed in SEEDS:
            tag = f"{p}-{seed}"
            groups = {k[1] for k in keys if k[0] == tag}
            check(len(groups) == (4 if p == "chewinggum" else 5), tag)
            all_groups.update((p, g) for g in groups)
            for g in groups:
                for variant in ["ema", "raw"]:
                    check(
                        {k[3] for k in keys if k[:3] == (tag, g, variant)}
                        == set(range(100, 100 * n + 1, 100)),
                        tag,
                    )
                raw = keys[tag, g, "raw", 500]
                ema = keys[tag, g, "ema", 100 * n]
                old = keys[tag, g, "historical", 500]
                old_gains.append(100 * (1 - ema / old))
                gains.append((raw - ema) * 100 / raw)
            trajectory = {
                s: mean(keys[tag, g, "ema", s] for g in groups) for s in range(100, 100 * n + 1, 100)
            }
            best.append(100 * (trajectory[n * 100] / min(trajectory.values()) - 1))
        by_product[p] = mean(gains)
        archive[p] = mean(old_gains)
    delta = mean(by_product.values())
    actual = mean(archive.values())
    check(abs(gate["main"]["vs_old"] - actual) < 1e-10, "archived control mismatch")
    check(
        len(all_groups) == 29 and len(keys) == gate["weights"] == 3084,
        "incomplete panel",
    )
    check(
        abs(gate["main"]["reduction"] - delta) < 1e-10
        and abs(gate["main"]["own_excess"] - mean(best)) < 1e-10,
        "aggregate mismatch",
    )
    check(
        gate["threshold"] == 4 and gate["downstream"] == (delta >= 4),
        "decision mismatch",
    )
    print(
        json.dumps(
            dict(
                reduction=delta,
                by_product=by_product,
                own_excess=mean(best),
                original_gate=delta >= 4,
                vs_archived=actual,
                supplementary_gate=actual >= 4,
                records=len(keys),
                raw_replay=bool(study),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--study",
        type=Path,
        help="Optional local study root with the original per-draw JSON files",
    )
    a = parser.parse_args()
    recount(a.folder, a.study)
