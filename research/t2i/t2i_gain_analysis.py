"""Post-hoc noise replication, forecast, timing, and matched-budget diagnostics. Never change picks."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from crisp_qwen.core.io import read, require, atomic_json, write_csv, staged_dir
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_view import numeric
from research.t2i.t2i_gain_bank import SEEDS, TIMES
from research.t2i.t2i_gain_review import verify
from research.t2i.t2i_gain_select import PRIMARY, validated


def data(src):
    return [numeric(q) for q in csv_rows(src)]


def checked(root):
    info = read(root / "report/score.json")
    require(
        verify(root) == info["seal"]
        and all(digest(root / "report" / k) == v for k, v in info["files"].items()),
        "Sealed result mismatch",
    )


def grouped(rows, fields):
    groups = defaultdict(list)
    for q in rows:
        groups[tuple(q[k] for k in fields)].append(q)
    return groups


def avg(values, key):
    return float(np.mean([x[key] for x in values]))


def signs(x):
    """Binary nonpositive votes. Keep base-rate agreement separate from within-cell agreement."""
    require(x.ndim == 2 and x.shape[1] == 4, "Four independent draws required")
    hits = (x <= 0).sum(1)
    agree = (1 - hits * (4 - hits) / 6).mean()
    p = hits.mean() / 4
    base = p * p + (1 - p) ** 2
    return dict(
        positive=1 - p,
        unanimous=np.mean((hits == 0) | (hits == 4)),
        agreement=agree,
        chance=base,
        kappa=(agree - base) / (1 - base) if base < 1 else None,
        halves=np.mean((x[:, :2].mean(1) > 0) == (x[:, 2:].mean(1) > 0)),
        mean=x.mean(),
        within_sd=x.std(1, ddof=1).mean(),
        between_sd=x.mean(1).std(ddof=1),
    )


def noise(curve, times):
    for (panel, seed), rows in grouped(curve, ["panel", "seed"]).items():
        for t in ("mean", *TIMES):
            sub = (
                rows
                if t == "mean"
                else [r for r in times if r["panel"] == panel and r["seed"] == seed and r["t"] == t]
            )
            x = np.array([[q[f"x{k}"] for k in range(4)] for q in sub])
            raw = [q["raw"] for q in sub if q["raw"] != ""]
            yield dict(
                panel=panel,
                seed=seed,
                t=t,
                n=len(sub),
                **signs(x),
                pos_self=len(raw),
                self_gain=avg(sub, "own"),
                bounded=avg(sub, "ratio"),
                raw_p50=np.median(raw) if raw else None,
                raw_abs_p95=np.percentile(np.abs(raw), 95) if raw else None,
            )


def consistency(results):
    for (panel, seed, g), rows in grouped(results, ["panel", "seed", "group"]).items():
        by = {r["method"]: r for r in rows}
        singles = [by[f"draw{k}"] for k in range(4)]
        pairs = [by[k] for k in ("first_two", "last_two")]
        yield dict(
            panel=panel,
            seed=seed,
            group=g,
            **{f"picked{k}": q["selected"] for k, q in enumerate(singles)},
            dispersion=np.ptp([q["selected"] for q in singles]),
            pair_equal=int(pairs[0]["selected"] == pairs[1]["selected"]),
            gap1=avg(singles, "excess"),
            gap2=avg(pairs, "excess"),
            gap4=by[PRIMARY]["excess"],
            hit1=np.mean([q["excess"] <= 5 for q in singles]),
            hit2=np.mean([q["excess"] <= 5 for q in pairs]),
            hit4=int(by[PRIMARY]["excess"] <= 5),
        )


def replication(results):
    for (panel, k), rows in grouped(results, ["panel", "method"]).items():
        by = {(q["group"], q["seed"]): q for q in rows}
        groups = sorted({q["group"] for q in rows})

        def pair(field):
            return np.array([[by[g, s][field] for s in SEEDS] for g in groups])

        diff = np.abs(np.diff(pair("selected"), axis=1))
        yield dict(
            panel=panel,
            method=k,
            n=len(groups),
            same=int((diff == 0).sum()),
            within100=int((diff <= 100).sum()),
            best_same=int((np.diff(pair("best"), axis=1) == 0).sum()),
            both5=int((pair("excess") <= 5).all(1).sum()),
            mae=diff.mean(),
            mean_pct=pair("excess").mean(),
        )


def assignment(results, loss):
    """Exact expectation if the same step multiset were randomly reassigned within product."""
    for (seed, k), rows in grouped(
        [q for q in results if q["panel"] == "main"], ["seed", "method"]
    ).items():
        by = defaultdict(list)
        for q in rows:
            by[q["group"].split("/")[0]].append(q)
        expected = 0
        for block in by.values():
            costs = np.array(
                [
                    [
                        100 * (loss[seed, q["group"], s["selected"]]["mse"] / q["minimum"] - 1)
                        for s in block
                    ]
                    for q in block
                ]
            )
            expected += costs.mean(1).sum()
        actual = avg(rows, "excess")
        yield dict(
            seed=seed,
            method=k,
            n=len(rows),
            actual=actual,
            random_expectation=expected / len(rows),
            advantage=expected / len(rows) - actual,
        )


def residual_rank(x):
    a = rankdata(x, axis=1)
    return a - a.mean(axis=0)


def association(x, y):
    a, b = map(residual_rank, (x, y))
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return np.sum(a * b) / den if den > 1e-10 else None


def forecast(curves, times, loss):
    """Correlate training signals with the *following* interval, preserving each product as a block."""
    rows = []
    band = {(q["seed"], q["group"], q["panel"], q["step"], q["t"]): q for q in times}
    for (seed, panel, g), points in grouped(curves, ["seed", "panel", "group"]).items():
        by = {x["step"]: x for x in points}
        step = 100 if panel == "main" else 10
        for h in [100] if panel == "main" else [10, 30, 50]:
            for s in range(200, 1001 - h, step):
                if s not in by:
                    continue
                q = by[s]
                a, b = (loss[seed, g, i] for i in (s, s + h))

                def sub(t):
                    return band[seed, g, panel, s, t]

                def delta(k):
                    return np.log(a[k] / b[k])

                def gain(k, ts):
                    return np.mean([sub(t)[k] for t in ts])

                def decline(ts):
                    return np.log(np.mean([b[f"t{t}"] for t in ts]) / np.mean([a[f"t{t}"] for t in ts]))

                hg, lg = decline(TIMES[:2]), decline(TIMES[2:])
                flag = q["high"] <= 0 and q["low"] > 0 and gain("own", TIMES[2:]) > 0
                rows.append(
                    dict(
                        seed=seed,
                        panel=panel,
                        group=g,
                        step=s,
                        h=h,
                        flag=int(flag),
                        split=int(hg > 0 and lg < 0),
                        high_worse=int(hg > 0),
                        low_fit=int(gain("own", TIMES[2:]) > 0),
                        improve=delta("mse"),
                        spread=hg - lg,
                        **{
                            k: q[k]
                            for k in (
                                "own",
                                "cross",
                                "ratio",
                                "high",
                                "low",
                                "gap",
                                "strength",
                                "votes",
                                "sd",
                                "batch",
                            )
                        },
                        **{f"x{t}": sub(t)["cross"] for t in TIMES},
                        **{f"next{t}": delta(f"t{t}") for t in TIMES},
                    )
                )
    return rows


def leads(events):
    for (seed, panel, h), values in grouped(events, ["seed", "panel", "h"]).items():
        data = grouped(values, ["group"])
        blocks = defaultdict(list)
        for (g,), rows in data.items():
            blocks[g.split("/")[0] if panel == "main" else "dense"].append({r["step"]: r for r in rows})
        pairs = [
            (k, "improve")
            for k in ("own", "cross", "ratio", "high", "low", "gap", "strength", "votes", "sd", "batch")
        ]
        pairs.extend([("gap", "spread"), *((f"x{t}", f"next{t}") for t in TIMES)])
        for k, target in pairs:
            coeff = []
            for curves in blocks.values():
                keys = sorted(set.intersection(*(set(c) for c in curves)))
                if len(keys) < 3:
                    continue
                x, y = [np.array([[c[s][name] for s in keys] for c in curves]) for name in (k, target)]
                val = association(x, y)
                if val is not None:
                    coeff.append(val)
            yield dict(
                seed=seed,
                panel=panel,
                h=h,
                metric=k,
                target=target,
                blocks=len(coeff),
                r=np.mean(coeff) if coeff else None,
                positive=sum(z > 0 for z in coeff),
            )


def cost(root):
    for job in read(root / "bank/plan.json"):
        for seed in SEEDS:
            probes, _, q = validated(root, job, seed)
            standard = [e for e in probes if e["end"] % 50 == 0]
            sparse = [e for e in probes if e["end"] in (200, 400, 600, 800)]
            yield dict(
                group=job["group"],
                n=len(job["ids"]),
                seed=seed,
                **q,
                every50_pct=100 * sum(e["total_seconds"] for e in standard) / q["base_seconds"],
                sparse_pct=100 * sum(e["total_seconds"] for e in sparse) / q["base_seconds"],
                delta=np.median([e["delta"] for e in probes]),
                lag=np.mean([e["end"] - e["step"] for e in probes]),
                batch_success=np.mean([e["batch_before"] > e["batch_after"] for e in probes]),
            )


def run(root):
    checked(root)
    c = data(root / "locked/curve.csv")
    t = data(root / "locked/times.csv")
    y = data(root / "report/selected.csv")
    losses = {(q["seed"], q["group"], q["step"]): q for q in data(root / "report/loss.csv")}
    f = forecast(c, t, losses)
    with staged_dir(root / "analysis") as out:
        for name, values in (
            ("noise", noise(c, t)),
            ("stability", consistency(y)),
            ("replication", replication(y)),
            ("assignment", assignment(y, losses)),
            ("events", f),
            ("lead", leads(f)),
            ("timing", cost(root)),
        ):
            write_csv(out / (name + ".csv"), list(values))
        atomic_json(
            out / "audit.json",
            dict(
                score=digest(root / "report/score.json"),
                files={v.name: digest(v) for v in out.glob("*.csv")},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
