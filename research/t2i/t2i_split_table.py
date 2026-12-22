"""Verify and summarize all paired attempts without peeking at any validation plot during sampling."""

from pathlib import Path
import argparse
import numpy as np

from crisp_qwen.core.io import read, require, write_csv, atomic_json
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_split_render import ARMS, SEEDS, BATCH
from research.t2i.t2i_split_score import check, read_code, names, reference, gallery
from research.t2i.t2i_split_metrics import transport, PAIRS, CUTS

METRICS = (
    "loss",
    "valid_rate",
    "diversity",
    "area_p10",
    "area_p50",
    "area_p90",
    "ref_p50",
    "w1_pp",
    "shape",
    "normalized",
    "held",
    "held_iou",
    "ref_coverage",
    "fresh",
    "near_rate",
    "scaled_rate",
    "collision",
    "repeat_rate",
    "exact_rate",
    "fine",
    "gap_fine",
    "rough",
    "gap_rough",
)


def read_rows(root, task, mode, code):
    """A whole-mode unit is a single defect on one device with its own assigned set of seeds."""
    first, n = SEEDS[mode]
    rows = {k: [] for k in ARMS}
    hashes = []
    receipts = []
    for j, key in enumerate(names(task, mode, n)):
        path = root / "results" / key
        rec = check(path, task, mode, j * BATCH, code)
        hashes.append(digest(path / "run.json"))
        chunk = read(root / "scores" / (key + ".json"))
        require(chunk["inputs"] == hashes, "Stale scores")
        for record in chunk["rows"]:
            rows[record["arm"]].append(record)
        receipts.append(rec)
    require(len({r["device"] for r in receipts}) == 1, "Mixed hardware within a panel")
    require(
        all([r["seed"] for r in arm] == list(range(first, first + n)) for arm in rows.values()),
        "Unpaired arms",
    )
    return rows, receipts, hashes


def summarize(rows, truth):
    q = transport(rows, truth)
    count = sum(r["pair_count"] for r in rows)
    require(count > 0 and count == q["valid"] * (q["valid"] - 1) // 2, "Wrong diversity denominator")
    q.update(
        pairs=count,
        diversity=sum(r["pair_sum"] for r in rows) / count,
        near_pairs=sum(r["pair_near"] for r in rows) / count,
    )
    q.update(
        near_rate=q["near"] / q["n"],
        scaled_rate=q["scaled_near"] / q["n"],
        repeat_rate=q["duplicates"] / q["n"],
        exact_rate=q["copies"] / q["n"],
    )
    return q


def changes(group, mode, rows):
    paired = [r["effects"] for r in rows if r["effects"]]
    require(len(paired) > 0, "No jointly valid quartets")
    avgs = {
        key: {metric: np.mean([p[key][metric] for p in paired]) for metric in paired[0][key]}
        for key in PAIRS
    }
    for stage in ("high", "low"):
        a, b = [avgs[k] for k in PAIRS if k.startswith(stage)]
        avgs[stage] = {name: (a[name] + b[name]) / 2 for name in a}
    for name, row in avgs.items():
        for cut in CUTS:
            low, high = row["low" + str(cut)], row["high" + str(cut)]
            row["share" + str(cut)] = low / (low + high) if low + high else np.nan
        yield dict(panel=mode, group=group, comparison=name, n=len(paired), **row)


def outcomes(root, sweep, transfer, validation, subset=False):
    by_key = {(v["group"], v["arm"]): float(v["loss"]) for v in csv_rows(validation)}
    entries = read(root / "inputs/plan.json")
    require(len(by_key) == 112 and len(entries) == 28, "Incomplete loss table")
    code = read_code(root)
    info = {}
    stage = []
    calls = []
    noise = {}
    verified = set()
    schedule = None
    for mode, (first, n) in SEEDS.items():
        for task in entries:
            g = task["group"]
            keys = names(task, mode, n)
            if subset and not all((root / "scores" / (k + ".json")).exists() for k in keys):
                continue
            rows, receipts, hashes = read_rows(root, task, mode, code)
            for key, rec, h in zip(keys, receipts, hashes):
                if rec["verified"]:
                    verified.add(rec["worker"])
                schedule = schedule or rec["times"]
                require(schedule == rec["times"], "Inconsistent shifted schedule")
                for seed, sha in zip(rec["seeds"], rec["trace"]["initial"]):
                    require(noise.setdefault(seed, sha) == sha, "Changed initial noise")
                info[key] = dict(
                    run=h, scores=digest(root / "scores" / (key + ".json")), device=rec["device"]
                )
            _, _, truth = gallery(*reference(task, sweep, transfer))
            for k in ARMS:
                q = summarize(rows[k], truth[g])
                stage.append(
                    dict(panel=mode, group=g, arm=k, device=receipts[0]["device"], loss=by_key[g, k], **q)
                )
            calls.extend(changes(g, mode, rows["A"]))
    if not subset:
        require(
            len(noise) == len(set(noise.values())) == 96
            and len(info) == 168
            and verified == {job["main"] for job in entries},
            "Unverified seed or pipeline",
        )
    return (
        stage,
        calls,
        dict(times=schedule, verified=sorted(verified), initial=noise, code=code, batches=info),
    )


def contrasts(a, b, c, d):
    return {
        "C-A": c - a,
        "C-B": c - b,
        "D-A": d - a,
        "B-A": b - a,
        "B-D": b - d,
        "high": (b - c + d - a) / 2,
        "low": (c - a + b - d) / 2,
        "interaction": b - c - d + a,
    }


def bootstrap(products):
    """Pairs stay together. Each selected product contributes ALL its defects, with multiplicity."""
    labels, index = np.unique(products, return_inverse=True)
    draw = np.random.default_rng(20261222).multinomial(
        len(labels), np.ones(len(labels)) / len(labels), size=10000
    )
    weights = draw[:, index]
    return weights / weights.sum(1, keepdims=True)


def difference_rows(data):
    """Return paired absolute changes by defect. Positive always means the second weight increased the metric."""
    names = list(data)
    categories = np.array([k.split("/")[0] for k in names])
    weights = bootstrap(categories)
    for metric in data[names[0]]:
        v = np.array([data[g][metric] for g in names])
        lo, hi = np.percentile(weights @ v, [2.5, 97.5])
        by_product = {k: np.mean(v[categories == k]) for k in np.unique(categories)}
        yield dict(
            metric=metric,
            delta=v.mean(),
            lo=lo,
            hi=hi,
            positive=int((v > 1e-12).sum()),
            negative=int((v < -1e-12).sum()),
            product_positive=sum(q > 1e-12 for q in by_product.values()),
            **by_product,
        )


def comparisons(stage, calls):
    for mode in SEEDS:
        rows = [r for r in stage if r["panel"] == mode]
        groups = sorted({r["group"] for r in rows})
        table = {(r["group"], r["arm"]): r for r in rows}
        changes = {(r["group"], r["comparison"]): r for r in calls if r["panel"] == mode}
        data = {}
        for g in groups:
            matrix = np.array([[table[g, k][m] for m in METRICS] for k in ARMS])
            for name, v in contrasts(*matrix).items():
                data.setdefault(name, {})[g] = dict(zip(METRICS, v))
            hi, lo = changes[g, "high"], changes[g, "low"]
            data.setdefault("high-minus-low change", {})[g] = {k: hi[k] - lo[k] for k in list(hi)[4:]}
        for name, values in data.items():
            for row in difference_rows(values):
                yield dict(panel=mode, comparison=name, **row)


def overall(rows, choice, fields):
    for label in SEEDS:
        for key in sorted({r[choice] for r in rows}):
            subset = [r for r in rows if r["panel"] == label and r[choice] == key]
            if not subset:
                continue
            scope = dict(
                panel=label, **{choice: key}, defects=len(subset), attempts=sum(r["n"] for r in subset)
            )
            if choice == "arm":
                scope.update(
                    {
                        k: sum(r[k] for r in subset)
                        for k in (
                            "valid",
                            "pairs",
                            "copies",
                            "duplicates",
                            "near",
                            "aligned_exact",
                            "scaled_near",
                        )
                    }
                )
            yield dict(**scope, **{k: np.mean([r[k] for r in subset]) for k in fields})


def run(root, sweep, transfer, out, subset=False):
    rows, calls, checks = outcomes(root, sweep, transfer, out / "validation.csv", subset)
    write_csv(out / "stages.csv", rows)
    write_csv(out / "intervention.csv", calls)
    write_csv(out / "arms.csv", list(overall(rows, "arm", METRICS)))
    write_csv(out / "changes.csv", list(overall(calls, "comparison", list(calls[0])[4:])))
    if not subset:
        write_csv(out / "contrasts.csv", list(comparisons(rows, calls)))
    atomic_json(out / "audit.json", checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sweep", "transfer", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--subset", action="store_true")
    run(**vars(p.parse_args()))
