"""Post-lock replay of Q1-Q3. Keep grids, training seeds and validation draws distinct."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, staged_dir, write_csv
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_position import locked as old_lar
from research.t2i.t2i_gain_score import aggregate, differences, readouts
from research.t2i.t2i_window_select import PRIMARY, WIDTHS
from research.t2i.t2i_window_controls import verify, control_key


def comparators(source, online):
    path = source / ("controls/previous.csv" if online else "locked/choices.csv")
    return {
        (int(r["seed"]), r["group"], 100 if r["panel"] == "main" else 10): r
        for r in csv_rows(path)
        if r["method"] == "joint" and r["panel"] in ("main", "dense30")
    }


def decisions(root, old, lar, online):
    seen = set()
    for r in csv_rows(root / "locked/decisions.csv"):
        seed, g, gap, w, k = int(r["seed"]), r["group"], int(r["grid"]), int(r["width"]), r["method"]
        if not online and gap == 100 and w == 50 and k.endswith(("Q2", "Q3", "joint")):
            # Ordinary tracks have at most one observation per 50 steps and no 50-step weights.
            continue
        yield r
        key = seed, g, gap, w
        if key in seen:
            continue
        seen.add(key)
        prev = old[seed, g, gap]
        ref = lar["original" if gap == 100 else "replay"][g]["layer_screen"]
        for name, step, cost, trigger, sha in (
            ("fixed500", 500, 500, 0, ""),
            ("LAR_prior", ref, ref, 0, ""),
            ("prior_joint", prev["selected"], prev["cost"], prev["alarm"], prev["weight"]),
        ):
            yield dict(
                r,
                method=name,
                selected=step,
                cost=cost,
                trigger=trigger,
                gate="",
                first="",
                eligible="",
                sha=sha,
            )

    yield from csv_rows(root / "controls/decisions.csv")


def compare(root, old, lar, online, loss):
    weights = read(root / "weights.json")
    lookup = {}
    for z in loss:
        key = z["seed"], z["group"], z["step"]
        require(key not in lookup and np.isfinite(z["mse"]) and z["mse"] > 0, "Invalid validation row")
        lookup[key] = z
    choices = set()
    checked = set()
    for r in decisions(root, old, lar, online):
        seed, g, gap, w = int(r["seed"]), r["group"], int(r["grid"]), int(r["width"])
        s, cost = int(r["selected"]), int(r["cost"])
        key = (seed, g, gap, w, r["method"])
        require(key not in choices and s <= cost <= 1000, "Duplicate or unaccounted selection")
        choices.add(key)
        steps = list(range(200, 1001, gap))
        vals = {t: lookup[seed, g, t]["mse"] for t in steps}
        hashes = weights[f"{seed}-{r['index']}"]
        if (seed, g, gap) not in checked:
            require(
                all(lookup[seed, g, t]["weight"] == hashes[str(t)] for t in steps),
                "Different checkpoint evaluated",
            )
            checked.add((seed, g, gap))
        require(s in vals and (not r["sha"] or hashes[str(s)] == r["sha"]), "Wrong choice")
        best = min(steps, key=vals.get)
        ref = lar["original" if gap == 100 else "replay"][g]["layer_screen"]
        yield dict(
            seed=seed,
            group=g,
            grid=gap,
            width=w,
            panel="main" if gap == 100 and not online else f"dense{gap}",
            method=r["method"],
            selected=s,
            cost=cost,
            alarm=int(r["trigger"]),
            gate=r["gate"],
            eligible=r["eligible"],
            first=r["first"],
            best=best,
            error=s - best,
            mse=vals[s],
            minimum=vals[best],
            excess=100 * (vals[s] / vals[best] - 1),
            vs500=100 * (vals[s] - vals[500]) / vals[best],
            vsLAR=100 * (vals[s] - vals[ref]) / vals[best],
        )


def run(root, source, history, out):
    seal, online = verify(root)
    calibrated = control_key(root)
    lar = old_lar(history / "panel", history / "locked")
    old = comparators(source, online)
    if online:
        from research.t2i.t2i_window_review import inventory, verify_inputs

        _, loss, audit = readouts(root, verifier=verify_inputs, inventory=inventory)
    else:
        _, loss, audit = readouts(source)
    require(len(loss) == len(audit) == (648 if online else 1080), "Missing validation observations")
    scores = list(compare(root, old, lar, online, loss))
    results, ci = [], []
    for w in WIDTHS:
        rows = [x for x in scores if x["width"] == w]
        results.extend(dict(width=w, **x) for x in aggregate(rows))
        if not online:
            ci.extend(dict(width=w, **x) for x in differences(rows))
    with staged_dir(out) as dest:
        for k, rows in (("loss", loss), ("selected", scores), ("summary", results), ("comparisons", ci)):
            if rows:
                write_csv(dest / (k + ".csv"), rows)
        atomic_json(dest / "audit.json", audit)
        require(
            verify(root) == (seal, online) and control_key(root) == calibrated,
            "Decisions changed during scoring",
        )
        atomic_json(
            dest / "score.json",
            dict(
                seal=seal,
                controls=calibrated,
                lar=digest(history / "locked/lock.json"),
                previous=digest(source / ("controls/previous.csv" if online else "locked/choices.csv")),
                files={f.name: digest(f) for f in sorted(dest.iterdir())},
            ),
        )
    for x in results:
        if (
            x["scope"] in ("main", "dense10", "transfer18")
            and x["width"] == 100
            and x["method"]
            in ("fixed500", "LAR_prior", "LAR_current", "Q1", "Q2", "Q3", "rank_only", PRIMARY)
        ):
            print(
                x["scope"],
                x["seed"],
                x["method"],
                round(x["mean_pct"], 3),
                x["within5"],
                x["n"],
                x["alarms"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "history", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
