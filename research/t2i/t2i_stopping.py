"""Evaluate training-only stopping signals with entire product categories held out."""

from statistics import mean

from research.t2i.t2i_alignment import first_signal
from crisp_qwen.core.io import require


def signals(trace):
    """No validation losses, scores or future values are used by the individual rules."""

    def candidate(method, threshold=None):
        return first_signal(trace, method, threshold) or trace[-1]["step"]

    result = {
        "decline": candidate("decline"),
        "rank": candidate("rank", 0.02),
        "clean_rank": candidate("clean_rank", 0.02),
        "correlation": candidate("corr", 0.98),
        "joint": candidate("joint"),
    }
    grid = {
        "corr": [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999],
        "rank": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        "clean_rank": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        "lar": [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002],
    }
    for method, thresholds in grid.items():
        for t in thresholds:
            result[f"{method}:{t:g}"] = candidate(method, t)
    return result


def cross_fit(panel, traces):
    """Choose thresholds on the other categories. Test the same selection procedure on fixed budgets."""
    require(panel and set(panel) == set(traces), "Unexpected defect labels")
    choices = {k: signals(trace) for k, trace in traces.items()}
    steps = sorted(next(iter(panel.values())))
    require(all(sorted(v) == steps for v in panel.values()), "Incomplete panel")
    for key, options in choices.items():
        require(set(options.values()) <= set(steps), "Unexpected feature cadence")
        options.update({f"fixed:{s}": s for s in steps})
    categories = {k.split("/")[0] for k in panel}
    require(len(categories) > 1, "Need at least two categories")
    names = list(next(iter(choices.values())))
    picked = {}
    for category in sorted(categories):
        training = [k for k in panel if k.split("/")[0] != category]

        def criterion(name):
            return (
                -mean(panel[k][choices[k][name]]["score"] for k in training),
                mean(choices[k][name] for k in training),
                name,
            )

        picked[category] = {}
        for label, fixed in [("heldout_rule", False), ("heldout_constant", True)]:
            winner = min((n for n in names if n.startswith("fixed:") == fixed), key=criterion)
            picked[category][label] = winner
            for key in panel:
                if key.split("/")[0] == category:
                    choices[key][label] = choices[key][winner]
    return choices, picked


def report(panel, traces, chosen):
    choices, picked = cross_fit(panel, traces)
    rows = []
    for key, opts in choices.items():
        data = panel[key]
        best = max(r["score"] for r in data.values())
        low = min(r["val_loss"] for r in data.values())
        # Post-hoc diagnostic, explicitly excluded from threshold fitting.
        extra = first_signal(traces[key], "lar_corr") or max(data)
        for method, step in dict(opts, exploratory_lar_corr=extra, selected=chosen[key]).items():
            r = data[step]
            rows.append(
                dict(
                    group=key,
                    method=method,
                    step=step,
                    abs_step_error=abs(step - chosen[key]),
                    score=r["score"],
                    regret=best - r["score"],
                    val_loss=r["val_loss"],
                    val_regret_pct=100 * (r["val_loss"] / low - 1),
                    shape=r["shape"],
                    near_rate=r["near"] / r["n"],
                    fresh=r["fresh"],
                    w1_pp=r["w1_pp"],
                )
            )
    aggregates = []
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == method]
        aggregates.append(
            dict(
                method=method,
                **{
                    field: mean(r[field] for r in subset)
                    for field in rows[0]
                    if field not in ("method", "group")
                },
            )
        )
    return rows, aggregates, picked


def compare(sweep, features, dest):
    """Reproduce the category split and policy table from two small CSV files."""
    import csv
    from collections import defaultdict

    from research.t2i.t2i_selection import select
    from crisp_qwen.core.io import atomic_json, staged_dir, write_csv

    panel = defaultdict(dict)
    traces = defaultdict(list)
    with sweep.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["group"]
            step = int(row["step"])
            require(step not in panel[key], "Duplicate stage")
            entry = {
                k: float(row[k])
                for k in (
                    "w1_pp",
                    "shape",
                    "near",
                    "fresh",
                    "area_fit",
                    "valid_rate",
                    "val_loss",
                    "score",
                )
            }
            panel[key][step] = dict(group=key, step=step, n=int(row["n"]), seed=int(row["seed"]), **entry)
    with features.open(newline="") as f:
        for row in csv.DictReader(f):
            # No validation field is available to the stopping rules.
            item = {
                k: float(row[k]) if row[k] else None
                for k in ("lar", "fg_lar", "rank", "clean_rank", "correlation")
            }
            traces[row["group"]].append(dict(step=int(row["step"]), **item))
    chosen = {}
    for key, stages in panel.items():
        steps = sorted(stages)
        cadence = steps[1] - steps[0] if len(steps) > 1 else 0
        require(
            cadence > 0
            and steps == list(range(2 * cadence, steps[-1] + 1, cadence))
            and [r["step"] for r in traces[key]] == [0, cadence] + steps,
            "Incomplete feature trace",
        )
        winner, ranked = select(list(stages.values()))
        require(
            all(abs(stages[r["step"]]["score"] - r["score"]) < 1.0e-10 for r in ranked), "Score mismatch"
        )
        chosen[key] = winner["step"]
    rows, aggregates, picked = report(panel, traces, chosen)
    with staged_dir(dest) as out:
        write_csv(out / "stopping.csv", rows)
        write_csv(out / "methods.csv", aggregates)
        atomic_json(out / "selected.json", chosen)
        atomic_json(out / "other-category.json", picked)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("sweep", "features", "dest"):
        parser.add_argument("--" + option, type=Path, required=True)
    compare(**vars(parser.parse_args()))
