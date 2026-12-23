"""Export small portable tables, without device paths, model tensors or raw image data."""

import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_target
from research.t2i.t2i_gain_analysis import data, grouped
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_window_analysis import checked
from research.t2i.t2i_window_select import PRIMARY

REFS = ("fixed500", "LAR_current", "LAR_prior", "rank_only", "prior_joint")


def export(path, rows):
    def compact(v):
        if not isinstance(v, (float, np.floating)):
            return v
        return int(v) if v.is_integer() else round(float(v), 7)

    with atomic_target(path) as tmp, tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: compact(v) for k, v in r.items()})


def minimal(r):
    return r["method"] not in REFS or r["width"] == 100


def units(root, report):
    from research.t2i import t2i_window_scale
    from research.t2i.t2i_window_controls import control_key

    d = read(root / "units/seal.json")
    f = root / "units/decisions.csv"
    require(
        d["parent"] == control_key(root)
        and digest(t2i_window_scale.__file__) == d["code"]
        and digest(f) == d["choices"],
        "Selection scale audit failed",
    )
    loss = {(x["seed"], x["group"], x["step"]): x for x in data(report / "loss.csv")}
    by = grouped(data(report / "selected.csv"), ("seed", "grid", "width", "method", "group"))
    values = defaultdict(list)
    for q in data(f):
        seed, g, s = q["seed"], q["group"], q["selected"]
        gap, w, k = q["grid"], q["width"], q["method"]
        ref = by[seed, gap, w, k, g]
        item = loss[seed, g, s]
        require(len(ref) == 1 and item["weight"] == q["weight"], "Scale/weight mismatch")
        values[seed, gap, w, k, q["scale"]].append(
            (100 * (item["mse"] / ref[0]["minimum"] - 1), ref[0]["excess"], q["trigger"])
        )
    require(sum(map(len, values.values())) == d["rows"], "Missing unit comparison")
    for (seed, gap, w, k, scale), z in values.items():
        x, y, h = np.array(z).T
        yield dict(
            seed=seed,
            grid=gap,
            width=w,
            method=k,
            scale=scale,
            n=len(z),
            alarms=h.sum(),
            mean_pct=x.mean(),
            within5=int((x <= 5).sum()),
            relative_pct=y.mean(),
            relative_within5=int((y <= 5).sum()),
        )


def panels(root, report, phase, tables):
    checked(root, report)
    tables["units"].extend(dict(phase=phase, **q) for q in units(root, report))
    audit = read(root / "analysis/audit.json")
    require(
        audit["score"] == digest(report / "score.json")
        and all(digest(root / "analysis" / name) == h for name, h in audit["files"].items()),
        "Changed analysis",
    )
    for k in ("limits", "seeds", "recency", "noise", "forecast"):
        for r in data(root / "analysis" / (k + ".csv")):
            tables[k].append(dict(phase=phase, **r))
    rows = data(report / "summary.csv")
    lar = {
        (r["seed"], r["scope"], r["width"]): r["mean_pct"] for r in rows if r["method"] == "LAR_current"
    }
    for r in rows:
        if r["scope"] not in ("dense100", "dense10", "main", "transfer18", "source10") or not minimal(r):
            continue
        r["vsLAR_prior"] = r.pop("vsLAR")
        r["vsLAR_current"] = r["mean_pct"] - lar[r["seed"], r["scope"], r["width"]]
        if r["method"] in REFS:
            r["width"] = ""
        r["pass28"] = r.pop("meets") if r["n"] == 28 else ""
        r.pop("meets", None)
        tables["summary"].append(dict(phase=phase, **r))
    picks = data(report / "selected.csv")
    methods = (
        *REFS,
        PRIMARY,
        "Q1",
        "Q2",
        "Q3",
        "rank_Q1",
        "rank_Q3",
        "warm_Q2",
        "carry_Q2",
        "one10_Q2",
        "every10_Q2",
        "every50_Q2",
        "rank_one10_Q2",
        "hold50_rank_Q2",
        "disjoint_rank_Q2",
    )
    for (seed, grid, w), sub in grouped(
        [x for x in picks if x["method"] == PRIMARY], ["seed", "grid", "width"]
    ).items():
        delays = [x["selected"] - x["eligible"] for x in sub if x["eligible"] != "" and x["alarm"]]
        tables["trigger"].append(
            dict(
                phase=phase,
                seed=seed,
                grid=grid,
                width=w,
                n=len(sub),
                hits=len(delays),
                first_allowed=sum(d == 0 for d in delays),
                mean_delay_if_triggered=np.mean(delays) if delays else None,
                rollbacks=sum(x["cost"] > x["selected"] for x in sub),
            )
        )
    if phase == "new":
        dense = [q for q in picks if q["grid"] == 10 and q["width"] == 100]
        by = {(q["seed"], q["group"], q["method"]): q for q in dense}
        loss = {(q["seed"], q["group"], q["step"]): q["mse"] for q in data(report / "loss.csv")}
        for (seed, g, k), q in by.items():
            if k != "Q2":
                continue
            other = [v for v in dense if v["method"] == "Q2" and v["group"] != g]
            tables["paired"].append(
                dict(
                    seed=seed,
                    group=g,
                    best=q["best"],
                    q2_step=q["selected"],
                    q2_pct=q["excess"],
                    gated_step=by[seed, g, PRIMARY]["selected"],
                    gated_pct=by[seed, g, PRIMARY]["excess"],
                    fixed_pct=by[seed, g, "fixed500"]["excess"],
                    lar_pct=by[seed, g, "LAR_current"]["excess"],
                    delta_vs500=q["vs500"],
                    other_3_mean_delta_both_seeds=np.mean([v["vs500"] for v in other]),
                    **{
                        f"fixed{step}_pct": 100 * (loss[seed, g, step] / q["minimum"] - 1)
                        for step in (300, 400)
                    },
                )
            )
    group = {}
    for r in picks:
        if r["method"] not in methods or not minimal(r):
            continue
        if r["method"] in REFS:
            r["width"] = ""
        if r["method"] == PRIMARY and r["width"] == 100:
            group[r["group"], r["seed"], r["grid"]] = r
        cols = (
            "seed",
            "panel",
            "group",
            "width",
            "method",
            "gate",
            "eligible",
            "first",
            "alarm",
            "selected",
            "cost",
            "best",
            "mse",
            "minimum",
            "excess",
            "vs500",
        )
        tables["choices"].append(dict(phase=phase, **{k: r[k] for k in cols}))
    ranks = {(q["group"], q["seed"], q["step"]): q for q in data(root / "locked/rank.csv")}
    parts = grouped(data(root / "analysis/sensitivity.csv"), ("seed", "grid", "metric", "method"))
    for (seed, grid, metric, method), sub in parts.items():
        tables["sensitivity"].append(
            dict(
                phase=phase,
                seed=seed,
                grid=grid,
                metric=metric,
                method=method,
                n=len(sub),
                mean_pct=np.mean([e["excess"] for e in sub]),
                within5=sum(e["excess"] <= 5 for e in sub),
            )
        )
    for row in data(root / "analysis/bounds.csv"):
        if row["width"] != 100:
            continue
        sel = group[row["group"], row["seed"], row["grid"]]
        late = ranks[row["group"], row["seed"], 1000]
        initial = ranks[row["group"], row["seed"], row["gate"]]
        tables["timing"].append(
            dict(
                phase=phase,
                **row,
                rank_end=late["rank"],
                norm_at_gate=initial["norm"],
                norm_end=late["norm"],
                norm_ratio=late["norm"] / initial["norm"] if row["opened"] else None,
                selected=sel["selected"],
                confirmed=sel["cost"],
                alarm=sel["alarm"],
                excess=sel["excess"],
            )
        )


def timings(root):
    for name, folder in (("local", ""), ("lab", "lab"), ("company", "company")):
        for i in (2, 6, 12, 25):
            location = root / "checks" / folder
            bench = read(location / f"bench-{i}.json")
            require(bench["index"] == i and bench["exact"] and bench["count"] == 12, "Bad paired timing")
            path = location / f"interval-10-{i}.json"
            sample = read(path) if name != "company" else None
            inside = drift = None
            if sample:
                require(
                    sample["exact"]
                    and sample["every"] == 10
                    and sample["count"] == 100
                    and sample["group"] == bench["group"]
                    and sample["device"] == bench["device"],
                    "Different calibration",
                )
                paired = np.array(sample["one"]).reshape(-1, sample["every"])
                inside = 100 * (paired.mean() / paired[:, :-1].mean() - 1)
                drift = 100 * (np.mean(sample["control"]) / np.mean(sample["none"]) - 1)
            yield dict(
                site=name,
                device=bench["device"],
                group=bench["group"],
                checkpointing=bench["checkpointing"],
                base_s=bench["baseline"],
                full_s=np.median(bench["rolling"]),
                extra_pct=bench["rolling_pct"],
                single_pair_pct=bench["one_pct"],
                base_mib=bench["none_MiB"],
                full_mib=bench["rolling_MiB"],
                every10_base_s=sample["baseline"] if sample else None,
                every10_extra_pct=sample["one_pct"] if sample else None,
                relative_to_same_loop_pct=inside,
                control_drift_pct=drift,
                exact=True,
            )


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    panels(root / "offline", root / "offline/final", "historical", tables)
    panels(root, root / "report", "new", tables)
    for k in ("accounting", "dependence"):
        tables[k] = data(root / "analysis" / (k + ".csv"))
    tables["cost"] = list(timings(root))
    tables["bootstrap"] = data(root / "offline/final/comparisons.csv")
    for q in tables["bootstrap"]:
        if q["reference"] == "vsLAR":
            q["reference"] = "vsLAR_prior"
    tables["replica"] = data(root / "checks/replay.csv")
    tables["lar-device"] = data(root / "checks/lar-device.csv")
    tables["q2-device"] = data(root / "checks/q2-device.csv")
    tables["device-signs"] = data(root / "checks/sign.csv")
    tables["overhead"] = [
        dict(track=k, **{a: b for a, b in v.items() if a != "receipt"})
        for k, v in read(root / "locked/receipts.json").items()
    ]
    for name, rows in tables.items():
        export(out / (name + ".csv"), rows)
        require(len(rows) == len(csv_rows(out / (name + ".csv"))), "Truncated table")
        print(name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
