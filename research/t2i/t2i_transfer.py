"""Lock T2I stop predictions from training telemetry, then evaluate them without tuning thresholds."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

from research.t2i.t2i_alignment import first_signal
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest

# Fixed by the Grid/Leather work, not inferred from any transfer outcome.
RULES = {
    "clean_rank": ("clean_rank", 0.02),
    "correlation": ("corr", 0.98),
    "joint": ("joint", None),
    "rank": ("rank", 0.02),
    "decline": ("decline", None),
}
PRIMARY = ("clean_rank", "correlation")
CONTROLS = (300, 500, 1000)
FIELDS = ("fg_tokens", "lar", "fg_lar", "rank", "clean_rank", "correlation")
FLAGS = {"correlation": "correlation_signal", "clean_rank": "clean_rank_signal", "joint": "joint_signal"}
STEPS = tuple(range(0, 1001, 100))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def decide(rows):
    """Replay the prefixes available to the worker. This input schema cannot carry losses or scores."""
    allowed = {"group", "step", *FIELDS, *FLAGS.values()}
    require(rows and all(set(r) == allowed for r in rows), "Unexpected field in training-only trace")
    require([int(r["step"]) for r in rows] == list(STEPS), "Incomplete or unordered checkpoints")
    require(len({r["group"] for r in rows}) == 1, "Mixed labels")
    numeric = []
    fired = {}
    for r in rows:
        step = int(r["step"])
        point = {k: float(r[k]) if r[k] not in ("", None) else None for k in FIELDS}
        require(
            all(v is not None and math.isfinite(v) for k, v in point.items() if k != "correlation"),
            "Bad feature",
        )
        c = point["correlation"]
        require(
            (c is None and step < 200) or (step >= 200 and c is not None and abs(c) <= 1.000001),
            "Bad correlation",
        )
        require(
            point["fg_tokens"] > 1 and point["fg_tokens"] == float(rows[0]["fg_tokens"]),
            "Changed probe size",
        )
        numeric.append(dict(step=step, **point))
        for name, (method, threshold) in RULES.items():
            now = first_signal(numeric, method, threshold) == step
            if name in FLAGS:
                require(int(r[FLAGS[name]]) == int(now), f"Training flag mismatch for {name} at {step}")
            if now:
                fired[name] = step
    return [
        dict(
            group=rows[0]["group"],
            method=name,
            step=fired.get(name, STEPS[-1]),
            triggered=int(name in fired),
            early=int(fired.get(name, STEPS[-1]) < STEPS[-1]),
        )
        for name in RULES
    ]


def freeze(root, labels, dest):
    """Read only alignment.csv for each model. Persist predictions before decoding evaluation data."""
    require(len(set(labels)) == len(labels) > 0, "Duplicate or missing label")
    hashes = {}
    out = []
    traces = []
    for group in labels:
        folder = root / group
        path = folder / "alignment.csv"
        require(
            not (folder / "validation.csv").exists(), "Training worker must not have a validation log"
        )
        hashes[group] = digest(path)
        rows = read_rows(path)
        require({r["group"] for r in rows} == {group} and digest(path) == hashes[group], "Wrong trace")
        out.extend(decide(rows))
        traces.extend(rows)
    with staged_dir(dest) as stage:
        write_csv(stage / "stops.csv", out)
        write_csv(stage / "features.csv", traces)
        atomic_json(
            stage / "lock.json",
            dict(
                rules=RULES,
                hashes=hashes,
                features=digest(stage / "features.csv"),
                predictions=digest(stage / "stops.csv"),
            ),
        )


def decisions(root):
    lock = read(root / "lock.json")
    require(
        lock["rules"] == {k: list(v) for k, v in RULES.items()}
        and lock["predictions"] == digest(root / "stops.csv")
        and lock["features"] == digest(root / "features.csv"),
        "Prediction lock mismatch",
    )
    labels = list(lock["hashes"])
    traces = read_rows(root / "features.csv")
    stops = read_rows(root / "stops.csv")
    expected = [r for group in labels for r in decide([x for x in traces if x["group"] == group])]
    require(
        len(traces) == len(labels) * len(STEPS)
        and [{k: str(v) for k, v in r.items()} for r in expected] == stops,
        "Predictions differ from their training prefixes",
    )
    return {g: {r["method"]: int(r["step"]) for r in stops if r["group"] == g} for g in labels}


def confirmation_pairs(plans):
    return [
        (group, step)
        for group, rules in plans.items()
        for step in sorted({*CONTROLS, *(rules[m] for m in PRIMARY)})
    ]


def generation_score(row):
    """Original four generation terms, normalized after dropping the validation objective."""
    return (
        0.40 * row["fresh"] + 0.20 * row["shape"] + 0.20 * row["area_fit"] + 0.05 * row["valid_rate"]
    ) / 0.85


def evaluate(plans, measurements, confirmation=False):
    """Outcomes cannot alter a recommendation. Validation appears only in retrospective annotations."""
    rows = []
    by_key = {(r["group"], r["step"]): r for r in measurements}
    expected = confirmation_pairs(plans) if confirmation else [(g, s) for g in plans for s in STEPS[2:]]
    require(
        len(by_key) == len(measurements) and set(by_key) == set(expected), "Missing or duplicate outcomes"
    )
    for group, rules in plans.items():
        controls = CONTROLS if confirmation else STEPS[2:]
        selected = {m: s for m, s in rules.items() if not confirmation or m in PRIMARY}
        selected.update({f"fixed_{s}": s for s in controls})
        subset = [v for (g, s), v in by_key.items() if g == group]
        require(len({(r["seed"], r["n"]) for r in subset}) == 1, "Unpaired samples")
        if not confirmation:
            require(
                all(math.isfinite(v["val_loss"]) and v["val_loss"] > 0 for v in subset),
                "Invalid post-hoc value",
            )
            optimum = min(subset, key=lambda x: (x["val_loss"], x["step"]))
        for name, step in selected.items():
            r = by_key[group, step]
            post = {}
            if not confirmation:
                post = dict(
                    val_loss=r["val_loss"],
                    min_step=optimum["step"],
                    excess_pct=100 * (r["val_loss"] / optimum["val_loss"] - 1),
                    step_error=abs(step - optimum["step"]),
                    within100=int(abs(step - optimum["step"]) <= 100),
                )
            rows.append(
                dict(
                    dataset=r["dataset"],
                    group=group,
                    method=name,
                    step=step,
                    early=int(step < 1000),
                    n=r["n"],
                    valid=r["valid"],
                    near=r["near"],
                    exact=r["copies"],
                    duplicates=r["duplicates"],
                    valid_rate=r["valid_rate"],
                    shape=r["shape"],
                    near_rate=r["near"] / r["n"],
                    fresh=r["fresh"],
                    w1_pp=r["w1_pp"],
                    quality=generation_score(r),
                    **post,
                )
            )
    return rows


def summarize(rows):
    """Micro counts and equal-defect means within each product, dataset, and pooled panel."""
    axes = {"all": rows}
    for r in rows:
        for key in (r["dataset"], r["group"].split("/")[0]):
            axes.setdefault(key, []).append(r)
    out = []
    for scope, values in axes.items():
        for method in sorted({r["method"] for r in values}):
            batch = [r for r in values if r["method"] == method]
            counts = {
                f: sum(r[f] for r in batch)
                for f in ("n", "valid", "near", "exact", "duplicates", "early")
            }
            averages = {
                f: mean(r[f] for r in batch)
                for f in batch[0]
                if f not in counts and f not in ("method", "group", "dataset")
            }
            item = dict(scope=scope, method=method, labels=len(batch), **counts, **averages)
            if "excess_pct" in item:
                item["median_excess_pct"] = median(r["excess_pct"] for r in batch)
            out.append(item)
    return out


def replay(lock, measurements, dest):
    """Reconstruct all tables from the locked feature trace and per-checkpoint measurements."""
    plans = decisions(lock)
    fields = ("n", "valid", "near", "copies", "duplicates", "step", "seed")
    with staged_dir(dest) as stage:
        for name in ("main", "check"):
            values = read_rows(measurements / f"{name}_outcomes.csv")
            for row in values:
                for k in fields:
                    row[k] = int(row[k])
                for k in ("valid_rate", "shape", "fresh", "area_fit", "w1_pp", "quality"):
                    row[k] = float(row[k])
                if name == "main":
                    row["val_loss"] = float(row["val_loss"])
                require(
                    0 <= row["near"] <= row["valid"] <= row["n"]
                    and math.isclose(row["valid"] / row["n"], row["valid_rate"])
                    and math.isclose(generation_score(row), row["quality"]),
                    "Inconsistent generation score",
                )
            rows = evaluate(plans, values, confirmation=name == "check")
            write_csv(stage / f"{name}_decisions.csv", rows)
            write_csv(stage / f"{name}_results.csv", summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("freeze", help="Record decisions before validation")
    prepare.add_argument("--training", type=Path, required=True)
    prepare.add_argument("--labels", type=Path, required=True, help="One product/defect key per line")
    analysis = actions.add_parser("replay", help="Compare outcomes at the previously frozen steps")
    analysis.add_argument("--lock", type=Path, required=True)
    analysis.add_argument("--measurements", type=Path, required=True)
    for cmd in (prepare, analysis):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.training, args.labels.read_text().splitlines(), args.out)
    else:
        replay(args.lock, args.measurements, args.out)
