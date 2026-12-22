"""Compare complete seeded text-to-mask panels with stored masks and withheld labels."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, staged_dir, write_csv


def rows_from(file):
    with file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("usable", "exact"):
            require(r.get(k, "False") in ("True", "False"), f"Invalid flag in {file}")
            r[k] = r.get(k) == "True"
        r["index"] = int(r["index"])
        for k, high in (("area_pct", 100), ("match", 1), ("closest_iou", 1)):
            r[k] = float(r[k])
            require(0 <= r[k] <= high, f"Invalid {k} in {file}")
        require(r["usable"] or r["match"] == 0, "Rejected samples must score zero")
    require(rows, f"Empty file {file}")
    return rows


def check_slots(rows, groups, count, seed=None):
    slots = {(r["group"], r["index"]) for r in rows}
    require(
        len(rows) == len(slots) and slots == {(g, i) for g in groups for i in range(count)},
        "Every arm needs all slots exactly once",
    )
    if seed is not None:
        require(all(int(r["seed"]) == seed + r["index"] for r in rows), "Seed order differs")


def summarize(name, group, rows, real):
    """Pool quantiles over attempts. Macro-average class scores and distances."""
    from scipy.stats import wasserstein_distance

    good = [r for r in rows if r["usable"]]
    different = {(r["group"], r["pixels"]) for r in good}
    keep = {(r["group"], r["pixels"]) for r in good if not r["exact"]}
    areas = [r["area_pct"] for r in rows]
    p10, p50, p90 = np.percentile(areas, (10, 50, 90))
    medians, errors, distances, scores = [], [], [], []
    for label in sorted({r["group"] for r in real}):
        samples = [r for r in rows if r["group"] == label]
        a = [r["area_pct"] for r in samples]
        b = [r["area_pct"] for r in real if r["group"] == label]
        medians.append(median(a))
        errors.append(abs(median(a) - median(b)))
        distances.append(wasserstein_distance(a, b))
        scores.append(mean(r["match"] for r in samples))
    return dict(
        arm=name,
        group=group,
        count=len(rows),
        valid=len(good),
        valid_pct=100 * len(good) / len(rows),
        blank=sum(v == 0 for v in areas),
        distinct=len(different),
        exact=sum(r["exact"] for r in good),
        keep=len(keep),
        area_p10_pct=p10,
        area_p50_pct=p50,
        area_p90_pct=p90,
        macro_median_pct=mean(medians),
        median_mae_pp=mean(errors),
        area_w1_pp=mean(distances),
        match_pct=100 * mean(scores),
        aligned80=sum(r["closest_iou"] >= 0.8 for r in good),
        matched_below80=sum(r["match"] for r in good if r["closest_iou"] < 0.8),
    )


def by_group(name, rows, real):
    categories = sorted({r["group"].split("/")[0] for r in real})
    labels = sorted({r["group"] for r in real})
    yield summarize(name, "all", rows, real)
    for key in categories + labels:

        def pick(records):
            return [r for r in records if r["group"] == key or r["group"].split("/")[0] == key]

        yield summarize(name, key, pick(rows), pick(real))


def paired_changes(panels, count):
    """Resample whole seed columns, keeping all defect labels together in each draw."""
    rng = np.random.default_rng(23)
    samples = rng.integers(count, size=(10000, count))
    rates = {}
    for name, rows in panels.items():
        by_seed = [[] for _ in range(count)]
        for row in rows:
            by_seed[row["index"]].append(row["match"])
        rates[name] = 100 * np.array([mean(v) for v in by_seed])
    for a, b in combinations(rates, 2):
        delta = rates[b] - rates[a]
        lo, hi = np.percentile(delta[samples].mean(axis=1), [2.5, 97.5])
        yield dict(baseline=a, arm=b, seeds=count, shape_change_pp=delta.mean(), p025_pp=lo, p975_pp=hi)


def compare(results, scores, arms, archives, dest):
    require(
        arms and len(set(arms + archives + ["real"])) == len(arms + archives) + 1,
        "Duplicate or missing arm",
    )
    real_file = scores / arms[0] / "real.csv"
    real = rows_from(real_file)
    groups = {r["group"] for r in real}
    first = read(results / arms[0] / "result.json")
    keys = ("manifest", "vae", "size", "steps", "cfg", "count", "seed", "batch")
    panels = {}
    output = list(by_group("real", real, real))
    for name in arms + archives:
        directory = scores / name
        verified = read(directory / "verified.json")
        rows = rows_from(directory / "per_mask.csv")
        require(digest(directory / "real.csv") == digest(real_file), "Changed reference")
        require(
            verified["count"] == len(rows) and verified["valid"] == sum(r["usable"] for r in rows),
            "Changed counts",
        )
        if name in arms:
            panels[name] = rows
            source = results / name / "result.json"
            run = read(source)
            require(
                digest(source) == verified["source"] and all(run[k] == first[k] for k in keys),
                "Different sampler or training panel",
            )
            identity = {
                (r["group"], r["index"]): (r["pixels"], r["valid"], r["seed"]) for r in run["rows"]
            }
            require(
                len(identity) == len(rows) == len(run["rows"])
                and all(
                    identity[r["group"], r["index"]] == (r["pixels"], r["usable"], int(r["seed"]))
                    for r in rows
                ),
                "Scored masks differ from the generated panel",
            )
        check_slots(rows, groups, first["count"], first["seed"] if name in arms else None)
        output.extend(by_group(name, rows, real))
    with staged_dir(dest) as stage:
        if len(panels) > 1:
            write_csv(stage / "paired.csv", list(paired_changes(panels, first["count"])))
        write_csv(stage / "overall.csv", [r for r in output if r["group"] == "all"])
        write_csv(stage / "classes.csv", [r for r in output if r["group"] != "all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "scores", "dest"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True, help="Seeded generation directories")
    p.add_argument("--archives", nargs="*", default=[], help="Unpaired historical mask directories")
    compare(**vars(p.parse_args()))
