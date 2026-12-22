"""Evaluate the fixed four-noise velocity objective using the actual weights selected by each route."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.io import read, require, write_csv
from research.t2i.t2i_loss_panel import SIGMA
from research.t2i.t2i_phase_stats import panel, STEPS
from research.t2i.t2i_split_render import ARMS


def route(draws, times, high, low):
    times = np.asarray(times)
    require(set(times) == {125, 375, 625, 875} and len(times) == 4, "Missing noise level")
    a, b = draws[high], draws[low]
    require(a.shape == b.shape and a.shape[-1] == len(times), "Bad time axis")
    return np.where(times >= 500, a, b)


def run(inputs, root, out):
    d = panel(root)
    plan = {row["group"]: row for row in read(inputs / "plan.json")}
    require(sorted(plan) == sorted(d["groups"]) and len(plan) == 28, "Wrong cohort")
    times = list(map(int, SIGMA))
    rows = []
    for g, values in zip(d["groups"], d["draw4"]):
        job = plan[g]
        ref = read(root / "repeat" / (g.replace("/", "-") + ".json"))
        require(job["panel"] == ref["panel"] and len(set(ref["seeds"])) == 4, "Wrong validation inputs")
        scores = {}
        for s in (300, 800):
            r = next(x for x in ref["results"] if x["step"] == s)
            require(job["weights"][str(s)] == r["weight"], "Wrong validation weight")
            scores[s] = values[STEPS.tolist().index(s)]
        for arm, (high, low) in ARMS.items():
            x = route(scores, times, high, low)
            rows.append(
                dict(
                    group=g,
                    arm=arm,
                    loss=x.mean(),
                    seed0=x[0].mean(),
                    other3=x[1:].mean(),
                    **{f"t{t}": x[:, times.index(t)].mean() for t in sorted(times)},
                    **{f"draw_{s}": v.mean() for s, v in zip(ref["seeds"], x)},
                )
            )
    write_csv(out / "validation.csv", rows)
    summary = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        summary.append(
            dict(
                arm=arm,
                **{k: np.mean([r[k] for r in group]) for k in group[0] if k not in ("arm", "group")},
            )
        )
    write_csv(out / "validation-means.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "root", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
