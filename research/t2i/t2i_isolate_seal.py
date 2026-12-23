"""Bind all decisions to optimizer, sampler, ranks and weights before releasing any new labels."""

import argparse
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, atomic_json, staged_dir, write_csv
from crisp_qwen.core.hashing import digest
from research.t2i import t2i_isolate_rules as rules
from research.t2i.t2i_isolate_train import records, SPANS
from research.t2i.t2i_ema_train import ema_records, budget
from research.t2i.t2i_window_train import dense_records
from research.t2i.t2i_window_select import NEW_SEEDS
from research.t2i.t2i_window_spectrum import __file__ as geometry_source
from research.t2i.t2i_window_controls import control_key
from research.t2i.t2i_gain_bank import DENSE, END
from research.t2i.t2i_loss_panel import csv_rows


def jobs(root):
    plan = [j for j in read(root / "bank/plan.json") if j["dense"]]
    require(len(plan) == len(DENSE) and {j["group"] for j in plan} == set(DENSE), "Incomplete panel")
    for seed in NEW_SEEDS:
        for j in plan:
            yield f"{seed}-{j['index']}", seed, j


def trace(root, key):
    return read(root / f"observations/{key}/trace.json")


def match(a, b, tag, span):
    """Verify the schedule, including non-identical numerics in the intervention-free prefix."""
    x, y = trace(a, tag), trace(b, tag)
    require(x["sources"] == y["sources"], "Source order changed")
    u, v = x["updates"], y["updates"]
    require(
        len(u) >= END and len(v) >= END and all(i["t"] == j["t"] for i, j in zip(u, v)),
        "Different training times",
    )
    equal = [i["indices"] == j["indices"] for i, j in zip(u, v)]
    require(
        all(flag for k, flag in enumerate(equal) if span == "ema" or k % 200 < 100),
        "Non-matched exposure",
    )
    d = np.array([abs(i["mse"] - j["mse"]) for i, j in zip(u, v)][:100])
    return dict(
        key=tag,
        paired_batches=sum(equal),
        prefix_mae=d.mean(),
        initial_gap=d[0],
        first_difference=int(np.where(d > 0)[0][0]) + 1 if d.any() else None,
    )


def index(root, old, arm):
    """Make the immutable inventory for the geometry workers, before importing validation."""
    table = {}
    provenance = {}
    comparisons = []
    require(digest(root / "bank/plan.json") == digest(old / "bank/plan.json"), "Wrong support panel")
    for tag, seed, j in jobs(root):
        if arm == "ema":
            raw, avg, meta = ema_records(root, j, seed)
            table[tag] = raw
            table[tag + "-ema"] = avg
            comparisons.append(match(root, old, tag, "ema"))
        else:
            span = int(arm)
            _, table[tag], meta = records(root, j, seed, span)
            base = trace(old, tag)
            live = trace(root, tag)
            require(
                live["sources"] == base["sources"]
                and all(q["t"] == r["t"] for q, r in zip(live["updates"], base["updates"])),
                "Different challenge",
            )
            if span == SPANS[1]:
                comparisons.append(match(root, root.parent / str(SPANS[0]), tag, span))
        provenance[tag] = meta
    file = root / "weights.json"
    if file.exists():
        require(read(file) == table, "Refuse to replace an existing inventory")
    else:
        atomic_json(file, table)
    if comparisons:
        write_csv(root / "pairing.csv", comparisons)
    return provenance


def candidates(root, tag, seed, j, events, span, isolated):
    geom = read(root / f"spectrum/{tag}.json")
    table = read(root / "weights.json")[tag]
    require(
        geom["name"] == tag
        and geom["source"] == digest(root / "weights.json")
        and geom["code"] == digest(geometry_source)
        and len(geom["rows"]) == len(table)
        and {str(q["step"]): q["sha"] for q in geom["rows"]} == table,
        "Wrong spectral data",
    )
    by = {q["step"]: q for q in geom["rows"]}
    ranks = {k: np.mean(v["rank"]) for k, v in by.items()}
    require(len(ranks) == 100 and min(ranks.values()) >= 1 and max(ranks.values()) <= 4, "Missing ranks")
    lar = [q for q in csv_rows(root / "lar.csv") if int(q["seed"]) == seed and q["group"] == j["group"]]
    require(len(lar) == 1 and lar[0]["sha"] == table[lar[0]["selected"]], "Wrong LAR weight")
    t = int(lar[0]["selected"])
    orders = [q["src"] for q in trace(root, tag)["updates"]]
    visits, windows, blocks = rules.readouts(j, seed, events, orders, span, ranks, isolated)
    anchors, allout = rules.baselines(events, len(j["ids"]), by)
    picks = rules.choose(blocks, windows, visits, allout)
    picks.update(anchors, LAR=(t, t, bool(int(lar[0]["trigger"]))))
    meta = dict(
        seed=seed,
        group=j["group"],
        index=j["index"],
        span=span,
        arm=str(span) if isolated else "original",
        n=len(j["ids"]),
    )
    decisions = [
        dict(**meta, method=k, step=s, cost=c, alarm=int(h), sha=table[str(s)])
        for k, (s, c, h) in picks.items()
    ]
    wrows = [
        dict(**meta, **x, all_snr=next((q["snr"] for q in allout if q["step"] == x["step"]), None))
        for x in windows
    ]
    brows = [dict(**meta, **x) for x in blocks]
    return decisions, wrows, brows


def ema_picks(root, tag, seed, j):
    n = len(j["ids"])
    limit = budget(j)
    table = read(root / "weights.json")
    for kind, name in [("raw", tag), ("ema", tag + "-ema")]:
        for rule, s in (
            ("80n", 80 * n),
            ("100n", 100 * n),
            ("80n+100", 80 * n + 100),
            ("250", 250),
            ("300", 300),
            ("500", 500),
        ):
            require(s <= limit, "Capped EMA arm")
            yield dict(
                seed=seed,
                group=j["group"],
                index=j["index"],
                n=n,
                method=rule,
                variant=kind,
                step=s,
                sha=table[name][str(s)],
                coarse=min(range(100, limit + 1, 100), key=lambda i: (abs(i - s), i)),
                mid=min(range(100, limit + 1, 50), key=lambda i: (abs(i - s), i)),
            )


def anchor_inputs(root):
    return {
        k: digest(root / k) for k in ("weights.json", "bank/plan.json", "design.txt", "amendment.txt")
    }


def freeze(root, old, arm):
    reference = control_key(old)
    provenance = index(root, old, arm)
    decisions = []
    windows = []
    blocks = []
    integrity = {}
    for tag, seed, j in jobs(root):
        if arm == "ema":
            decisions.extend(ema_picks(root, tag, seed, j))
            continue
        span = int(arm)
        for base, live in [(old, False), (root, True)]:
            if live:
                events, _, meta = records(base, j, seed, span)
                require(meta == provenance[tag], "Changed paired observations")
            else:
                events, _, meta = dense_records(old, j, seed)
                require(read(old / "locked/receipts.json")[tag] == meta, "Historical trace changed")
            for arr, sub in zip(
                (decisions, windows, blocks), candidates(base, tag, seed, j, events, span, live)
            ):
                arr.extend(sub)
            integrity[("active/" if live else "original/") + tag] = digest(base / f"spectrum/{tag}.json")
    if arm != "ema":
        for p in (root, old):
            integrity["lar" if p == root else "original_lar"] = digest(p / "lar.csv")
        old_q2 = {
            (q["seed"], q["group"]): int(q["selected"])
            for q in csv_rows(old / "locked/decisions.csv")
            if q["method"] == "Q2" and q["width"] == "100" and q["grid"] == "10"
        }
        require(
            all(
                old_q2[str(q["seed"]), q["group"]] == q["step"]
                for q in decisions
                if q["method"] == "Q2" and q["arm"] == "original"
            ),
            "Prior Q2 did not reproduce",
        )
    with staged_dir(root / "locked") as d:
        for k, values in (("decisions", decisions), ("rolling", windows), ("blocks", blocks)):
            if values:
                write_csv(d / (k + ".csv"), values)
        atomic_json(
            d / "evidence.json", dict(trajectories=provenance, geometry=integrity, previous=reference)
        )
        atomic_json(
            d / "seal.json",
            dict(
                arm=arm,
                inputs=anchor_inputs(root),
                selector=digest(Path(__file__)),
                rules=digest(rules.__file__),
                files={f.name: digest(f) for f in sorted(d.iterdir())},
            ),
        )


def verify(root):
    f = root / "locked/seal.json"
    d = read(f)
    names = {"decisions.csv", "evidence.json"}
    if d["arm"] != "ema":
        names.update(["blocks.csv", "rolling.csv"])
    require(
        d["arm"] in ("100", "200", "ema")
        and d["inputs"] == anchor_inputs(root)
        and d["selector"] == digest(Path(__file__))
        and d["rules"] == digest(rules.__file__)
        and set(d["files"]) == names
        and all(digest(root / "locked" / k) == v for k, v in d["files"].items()),
        "Unverified isolation/EMA decisions",
    )
    return digest(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("index", "freeze"))
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("arm", choices=("100", "200", "ema"))
    a = p.parse_args()
    {"index": index, "freeze": freeze}[a.op](a.root, a.old, a.arm)
