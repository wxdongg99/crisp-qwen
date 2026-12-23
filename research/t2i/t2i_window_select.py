"""Training-only Q1/Q2/Q3. Seal choices before joining any reference losses."""

from pathlib import Path
import argparse
import numpy as np
from crisp_qwen.core.io import read, require, write_csv, atomic_json, staged_dir
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_select import validated, paired
from research.t2i.t2i_gain_bank import END, SEEDS, TIMES
from research.t2i.t2i_window_spectrum import WIDTHS

NEW_SEEDS = (73, 101)
PRIMARY = "rank_Q2"
EPS = 1e-12


def plateau(points, step, spacing=100, multiplier=1.0):
    keys = [step - 2 * spacing, step - spacing, step]
    if not all(k in points for k in keys):
        return False
    values = np.array([points[s]["rank"] for s in keys])
    return bool(
        np.ptp(values.mean(1)) <= 0.05 * multiplier
        and np.median(np.ptp(values, axis=0)) <= 0.15 * multiplier
    )


def precompute(events, n):
    """Fractional transfer per eligible update and template log differences. Never give missing edges a vote."""
    out = []
    for e in events:
        if len(e["used"]) == n:
            continue
        own, x, _ = paired(e, n)
        before = np.asarray(e["before"])
        after = np.asarray(e["after"])
        by_source = (np.log(before) - np.log(after)).mean(axis=(0, 2))
        by_source[e["used"]] = np.nan
        out.append((e["step"], x, own, by_source))
    require(out and all(a[0] < b[0] for a, b in zip(out, out[1:])), "Bad update order")
    return tuple(np.array(v) for v in zip(*out))


def rolling(inputs, s, w):
    steps, x, own, by_source = inputs
    lo, hi = np.searchsorted(steps, [s - w, s], side="right")
    z = x[lo:hi]
    if not len(z):
        return None
    sx = by_source[lo:hi]
    counts = np.isfinite(sx).sum(0)
    per = np.nansum(sx, axis=0)[counts > 0] / counts[counts > 0]
    u = z.mean(axis=(1, 2))
    sigma = float(u.std(ddof=1)) if len(z) > 1 else None
    noise = z.mean(axis=(0, 2))
    return dict(
        n=int(len(z)),
        seen=int(len(per)),
        sources=int(len(counts)),
        minimum=int(counts.min()),
        total=u.sum(),
        gain=u.mean(),
        std=sigma,
        snr=u.mean() / sigma if sigma is not None and sigma > EPS else None,
        balanced=per.mean(),
        own=own[lo:hi].mean(),
        noise_sd=noise.std(ddof=1),
        positive=int((noise > 0).sum()),
        **{f"t{t}": v for t, v in zip(TIMES, z.mean((0, 1)))},
        **{f"noise{i}": v for i, v in enumerate(noise)},
    )


def alarm(rows, key, gate=0, threshold=0.10, confirm_gap=10):
    """Wait for two qualifying observations and restore the first one. No pre-gate increments."""
    previous = set()
    first = valid = None
    for r in rows:
        s, w = r["step"], r["width"]
        if gate is None or s < gate + w * (2 if key in ("Q3", "joint") else 1):
            continue
        measure = r[
            {"Q1": "gain", "Q2": "snr", "Q3": "cos", "joint": "snr", "balanced": "balanced"}.get(key, key)
        ]
        if measure is None or (key == "joint" and r["cos"] is None):
            continue
        valid = s if valid is None else valid
        hit = measure <= (threshold if key in ("Q2", "joint") else 0)
        if key == "joint":
            hit = hit and r["cos"] <= 0
        if hit:
            if first is None:
                first = s
            if s - confirm_gap in previous:
                return s - confirm_gap, s, True, valid, first
            previous.add(s)
    return END, END, False, valid, first


def select(rows, points, gap):
    out = {}

    def first(spacing, mult):
        return next(
            (s for s in sorted(points) if s % gap == 0 and plateau(points, s, spacing, mult)), None
        )

    gate = first(100, 1)

    def add(name, key, delay=0, threshold=0.1, distance=gap):
        vals = alarm(rows, key, delay, threshold, distance)
        out[name] = (*vals, delay)

    for k in ("Q1", "Q2", "Q3", "joint", "balanced", *(f"t{t}" for t in TIMES)):
        add(k, k)
        if k != "balanced" and not k.startswith("t"):
            add("rank_" + k, k, gate)
            add("warm_" + k, k, 300)
    for name, th in (("zero", 0.0), ("weak", 0.2)):
        add(name + "_Q2", "Q2", threshold=th)
        add(name + "_rank_Q2", "Q2", gate, th)
    for mult, label in ((0.5, "tight"), (2.0, "loose")):
        add(label + "_rank_Q2", "Q2", first(100, mult))
    if gap == 10:
        add("short_rank_Q2", "Q2", first(50, 1))
        add("hold50_Q2", "Q2", distance=50)
        add("hold50_rank_Q2", "Q2", gate, distance=50)
    out["rank_only"] = (gate or END, gate or END, gate is not None, gate, gate, gate)
    return out


def process(root, job, seed, probes, weights, cadences):
    tag = f"{seed}-{job['index']}"
    spectrum = read(root / f"spectrum/{tag}.json")
    require(
        spectrum["name"] == tag
        and spectrum["source"] == digest(root / "weights.json")
        and spectrum["code"] == digest(Path(__file__).with_name("t2i_window_spectrum.py")),
        "Spectra drift",
    )
    points = {x["step"]: x for x in spectrum["rows"]}
    require(
        {str(k): x["sha"] for k, x in points.items()} == weights and len(points) == len(spectrum["rows"]),
        "Wrong LoRA",
    )
    meta = dict(seed=seed, group=job["group"], index=job["index"])
    stages = []
    for s, z in points.items():
        rank = np.array(z["rank"])
        require(rank.shape == (128,) and np.min(rank) >= 1 - 1e-7 and np.max(rank) <= 4.00001, "Bad rank")
        stages.append(
            dict(
                **meta,
                step=s,
                rank=rank.mean(),
                norm=z["norm"],
                stable=int(plateau(points, s)),
                **{f"rank_{k}": m for k, m in zip("qkvo", rank.reshape(32, 4).mean(0))},
            )
        )
    changes = precompute(probes, len(job["ids"]))
    timeline = []
    decisions = []
    for gap in cadences:
        for w in WIDTHS:
            base = dict(**meta, grid=gap, width=w)
            rows = []
            for step in range(200, END + 1, gap):
                z = points[step]
                data = rolling(changes, step, w)
                if not data:
                    continue
                cos, magnitude = z["angles"].get(str(w), (None, None))
                rows.append(
                    dict(**base, step=step, rank=np.mean(z["rank"]), cos=cos, movement=magnitude, **data)
                )
            require(rows, "No measurements")
            timeline.extend(rows)
            for method, (s, cost, fire, eligible, first, gate) in select(rows, points, gap).items():
                decisions.append(
                    dict(
                        **base,
                        method=method,
                        selected=s,
                        cost=cost,
                        trigger=int(fire),
                        gate=gate,
                        first=first,
                        eligible=eligible,
                        sha=weights[str(s)],
                    )
                )
    return stages, timeline, decisions


def freeze(root, source, online):
    jobs = read(source / "bank/plan.json")
    weights = read(root / "weights.json")
    stages = []
    timeline = []
    decisions = []
    records = {}
    if online:
        from research.t2i.t2i_window_train import dense_records
    for seed in NEW_SEEDS if online else SEEDS:
        for j in jobs:
            if online and not j["dense"]:
                continue
            key = f"{seed}-{j['index']}"
            probes, archive, rec = (dense_records if online else validated)(source, j, seed)
            require(weights[key] == archive, "Wrong weight table")
            records[key] = rec
            for dst, values in zip(
                (stages, timeline, decisions),
                process(root, j, seed, probes, archive, (100, 10) if j["dense"] else (100,)),
            ):
                dst.extend(values)
    require(len(records) == len(weights) == (8 if online else 56), "Incomplete experiment")
    with staged_dir(root / "locked") as dest:
        for k, rows in (("rank", stages), ("signals", timeline), ("decisions", decisions)):
            write_csv(dest / (k + ".csv"), rows)
        atomic_json(dest / "receipts.json", records)
        atomic_json(
            dest / "lock.json",
            dict(
                online=online,
                design=digest(root / "design.txt"),
                weights=digest(root / "weights.json"),
                code=digest(Path(__file__)),
                files={f.name: digest(f) for f in sorted(dest.iterdir())},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--online", action="store_true")
    freeze(**vars(p.parse_args()))
