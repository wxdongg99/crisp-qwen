"""Post-seal scoring for real AdamW trajectories and the two historical comparators."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv, atomic_json, staged_dir
from research.t2i.t2i_gain_bank import SEEDS, TIMES, DENSE
from research.t2i.t2i_gain_select import PRIMARY
from research.t2i.t2i_gain_review import verify, weights, identity, check_record, REPLAYS
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_position import locked as old_lar
from research.t2i.t2i_split_table import bootstrap

DEV = ("grid", "leather")
BASE = ("fixed500", "LAR_prior")


def readouts(root, seed_filter=None, *, verifier=verify, inventory=weights):
    key = verifier(root)
    cache = read(root / "review/input/index.json")
    require(cache["seal"] == key and cache["seeds"] == list(REPLAYS), "Unexpected label cache")
    meta = {}
    table = {}
    results = []
    for name, job, s, sha in inventory(root):
        seed = int(name.split("-")[0])
        if seed_filter and seed != seed_filter:
            continue
        g = job["group"]
        sig = identity(key, name, job, s, sha, cache)
        file = root / "review/main" / name / f"{s}.json"
        rec = read(file)
        m = check_record(rec, sig)
        meta[f"{name}/{s}"] = digest(file)
        table[seed, g, s] = m
        results.append(
            dict(
                seed=seed,
                group=g,
                step=s,
                mse=m.mean(),
                weight=sha,
                device=rec["device"],
                **{f"t{t}": m[:, :, j].mean() for j, t in enumerate(TIMES)},
                **{f"draw{j}": v.mean() for j, v in enumerate(m)},
                **{f"image{j}": v.mean() for j, v in enumerate(m.transpose(1, 0, 2))},
            )
        )
    return table, results, meta


def grid(panel):
    return list(range(200, 1001, 100 if panel == "main" else 10))


def compare(root, curves, lar):
    decisions = csv_rows(root / "locked/choices.csv")
    binding = read(root / "locked/weights.json")
    groups = {j["group"]: j["index"] for j in read(root / "bank/plan.json")}
    by = defaultdict(dict)
    for q in decisions:
        g = q["group"]
        seed = int(q["seed"])
        k = q["method"]
        series = by[seed, g, q["panel"]]
        require(
            k not in series and q["weight"] == binding[f"{seed}-{groups[g]}"][q["selected"]],
            "Duplicate choice or wrong weight",
        )
        series[k] = (int(q["selected"]), int(q["cost"]), int(q["alarm"]))
    require(len(by) == len(SEEDS) * (28 + 2 * len(DENSE)), "Incomplete choices")
    for (seed, g, panel), methods in by.items():
        steps = grid(panel)
        values = {s: curves[seed, g, s].mean() for s in steps}
        best = min(steps, key=values.get)
        old = "original" if panel == "main" else "replay"
        predicted = lar[old][g]["layer_screen"]
        methods.update(fixed500=(500, 500, 0), LAR_prior=(predicted, predicted, 0))
        require(PRIMARY in methods and len(methods) == (21 if panel == "main" else 19), "Missing methods")
        for k, (s, cost, alarm) in methods.items():
            require(s in steps and s <= cost <= 1000, "Look-ahead or invalid checkpoint")
            excess = 100 * (values[s] / values[best] - 1)
            yield dict(
                seed=seed,
                group=g,
                panel=panel,
                method=k,
                selected=s,
                cost=cost,
                alarm=alarm,
                best=best,
                error=s - best,
                mse=values[s],
                minimum=values[best],
                excess=excess,
                vs500=100 * (values[s] - values[500]) / values[best],
                vsLAR=100 * (values[s] - values[predicted]) / values[best],
            )


def aggregate(rows):
    group = defaultdict(list)
    for r in rows:
        p = r["panel"]
        c = r["group"].split("/")[0]
        names = [p]
        if p == "main":
            names.extend([c, "source10" if c in DEV else "transfer18"])
        for name in names:
            group[r["seed"], name, r["method"]].append(r)
    for (seed, scope, k), values in sorted(group.items()):

        def col(field):
            return np.asarray([r[field] for r in values])

        n = len(values)
        ex = col("excess")
        err = col("error")
        vs = col("vs500")
        yield dict(
            seed=seed,
            scope=scope,
            method=k,
            n=n,
            mean_pct=ex.mean(),
            median_pct=np.median(ex),
            p90_pct=np.percentile(ex, 90),
            max_pct=ex.max(),
            within2=int((ex <= 2).sum()),
            within5=int((ex <= 5).sum()),
            exact=int((err == 0).sum()),
            early=int((err < 0).sum()),
            late=int((err > 0).sum()),
            within100=int((abs(err) <= 100).sum()),
            mean_step=col("selected").mean(),
            mean_cost=col("cost").mean(),
            alarms=col("alarm").sum(),
            mse=col("mse").mean(),
            vs500=vs.mean(),
            vsLAR=col("vsLAR").mean(),
            wins=int((vs < -1e-10).sum()),
            ties=int((abs(vs) < 1e-10).sum()),
            meets=int(ex.mean() <= 2 and int((ex <= 5).sum()) * 10 >= 9 * n),
        )


def differences(rows):
    """Pair both training seeds by defect and resample intact products."""
    main = [r for r in rows if r["panel"] == "main"]
    names = sorted({r["group"] for r in main})
    prods = np.asarray([k.split("/")[0] for k in names])
    w = bootstrap(prods)
    lookup = {(r["method"], r["group"], r["seed"]): r for r in main}
    for k in sorted({r["method"] for r in main}):
        for target in ("vs500", "vsLAR"):
            a = np.array([[lookup[k, g, s][target] for s in SEEDS] for g in names])
            x = a.mean(1)
            lo, hi = np.percentile(w @ x, [2.5, 97.5])
            yield dict(
                method=k,
                reference=target,
                mean=x.mean(),
                lo=lo,
                hi=hi,
                both_win=int(np.all(a < -1e-10, axis=1).sum()),
                both_lose=int(np.all(a > 1e-10, axis=1).sum()),
                **{c: x[prods == c].mean() for c in sorted(set(prods))},
            )


def run(root, history, out):
    key = verify(root)
    data, loss, audit = readouts(root)
    require(len(data) == len(loss) == 1080, "Missing validation cells")
    scores = list(compare(root, data, old_lar(history / "panel", history / "locked")))
    results = list(aggregate(scores))
    with staged_dir(out) as dest:
        for f, rows in (
            ("loss", loss),
            ("selected", scores),
            ("summary", results),
            ("comparisons", list(differences(scores))),
        ):
            write_csv(dest / (f + ".csv"), rows)
        atomic_json(dest / "audit.json", audit)
        require(verify(root) == key, "Changed choices")
        atomic_json(
            dest / "score.json",
            dict(
                seal=key,
                replicates=list(SEEDS),
                files={f.name: digest(f) for f in sorted(dest.iterdir())},
            ),
        )
    for r in results:
        if r["scope"] in ("main", "transfer18", "dense30") and r["method"] in (*BASE, PRIMARY):
            print(r["scope"], r["seed"], r["method"], r["mean_pct"], r["within5"], r["n"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
