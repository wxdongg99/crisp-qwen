"""Seal gain-based checkpoint decisions without reading validation images, losses or fitted labels."""

import argparse
from pathlib import Path
from collections import Counter
import numpy as np

from crisp_qwen.core.io import read, require, write_csv, atomic_json, staged_dir
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_bank import batches, windows, TIMES, SEEDS, END, NOISE, DENSE
from research.t2i.t2i_resume import fingerprint
from research.t2i.train_t2i_mask import WEIGHTS, SOURCE_SHA

PRIMARY = "joint"
SPARSE = ("sparse", "lean")
EPS = 1e-12


def validated(root, job, seed):
    i = job["index"]
    path = root / "observations" / f"{seed}-{i}"
    done = read(path / "done.json")
    for f in ("launch.json", "signals.json", "trace.json"):
        require(done["files"][f] == digest(path / f), "Changed record " + str(path / f))
    info = read(path / "launch.json")
    trace = read(path / "trace.json")
    data = read(path / "signals.json")
    modules = [digest(root / "research/t2i" / f"t2i_gain_{k}.py") for k in ("train", "bank")]
    require(
        info["key"] == done["key"] == fingerprint([job, seed, END, SOURCE_SHA, *modules])
        and all(v["index"] == i and v["seed"] == seed for v in (info, trace, data))
        and info["trainer"] == SOURCE_SHA
        and data["group"] == job["group"]
        and data["ids"] == job["ids"]
        and digest(root / f"bank/{i}.safetensors") == job["sha"]
        and data["step"] == done["steps"] == END,
        "Job mismatch",
    )
    updates = trace["updates"]
    src = trace["sources"]
    n = len(job["ids"])
    order = batches(len(src), seed)
    require(
        len(src) == len(job["files"]) - 1
        and set(src) == set(range(n))
        and len(set(Counter(src).values())) == 1
        and len(updates) == END,
        "Incomplete dataset or trajectory",
    )
    for s, (event, ids) in enumerate(zip(updates, order), 1):
        require(
            event["indices"] == ids
            and event["src"] == [src[k] for k in ids]
            and event["step"] == s
            and len(event["t"]) == 4
            and 1 <= min(event["t"]) <= max(event["t"]) <= 1000
            and event["mse"] > 0,
            "Unpaired batch",
        )
    stride = 10 if job["dense"] else 50
    cand = 10 if job["dense"] else 100
    schedule = windows(order, src, n, stride)
    probes = data["signals"]
    require(
        len(probes) == done["probes"] == len(schedule)
        and [int(x) for x in data["weights"]] == list(range(cand, END + 1, cand))
        and len(set(data["weights"].values())) == END // cand
        and WEIGHTS in done["files"],
        "Missing readouts",
    )
    for e, (s, end) in zip(probes, schedule.items()):
        u = updates[s - 1]
        require(
            e["step"] == s
            and e["end"] == end
            and e["used"] == sorted(set(u["src"]))
            and e["batch_before"] == u["mse"]
            and e["batch_after"] > 0
            and e["delta"] > 0
            and e["total_seconds"] >= e["seconds"] > 0,
            "Stale update",
        )
    overhead = sum(e["total_seconds"] for e in probes)
    baseline = done["train_seconds"] - overhead
    require(baseline > 0, "Timer mismatch")
    return (
        probes,
        data["weights"],
        dict(
            device=info["device"],
            probes=len(probes),
            skipped=END // stride - len(probes),
            seconds=done["train_seconds"],
            probe_seconds=overhead,
            base_seconds=baseline,
            overhead_pct=100 * overhead / baseline,
            receipt=digest(path / "done.json"),
        ),
    )


def paired(event, n, lean=False):
    """Mean source errors before taking the relative reduction. A repeated source votes once."""
    a, b = (np.asarray(event[k], float) for k in ("before", "after"))
    require(
        a.shape == b.shape == (len(NOISE), n, len(TIMES))
        and np.isfinite([a, b]).all()
        and (a > 0).all()
        and (b > 0).all(),
        "Bad probe array",
    )
    inside = event["used"]
    outside = sorted(set(range(n)) - set(inside))
    require(
        inside and outside and sorted(set(inside)) == inside and max(inside) < n and min(inside) >= 0,
        "Bad partition",
    )

    def rate(ids):
        if lean:
            ids = [ids[(event["end"] // 200 - 1) % len(ids)]]
        left = a[:, ids, :].mean(1)
        return (left - b[:, ids, :].mean(1)) / left

    return rate(inside), rate(outside), 1 - event["batch_after"] / event["batch_before"]


def window(events, n, lean=False):
    p = [paired(e, n, lean) for e in events]
    own, cross, matched = map(lambda z: np.mean(z, axis=0), zip(*p))
    denom = np.abs(own) + np.abs(cross)
    ratio = np.divide(cross, denom, out=np.zeros_like(cross), where=denom > EPS)
    high = ratio[:, :2].mean(1)
    low = ratio[:, 2:].mean(1)
    avg = ratio.mean(1)
    low_fit = own[:, 2:].mean(1) > 0
    drift = (high <= 0) & (low > 0) & low_fit
    combined = (avg <= 0) | drift
    strength = np.where((low > 0) & low_fit, np.minimum(avg, high), avg)
    return dict(
        own=own,
        cross=cross,
        matched=matched,
        ratio=ratio,
        high=high,
        low=low,
        mean=avg,
        divergence=low - high,
        drift=drift,
        vote=combined,
        strength=strength,
    )


def statistics(w):
    x, s = w["cross"].mean(1), w["own"].mean(1)
    neg = int((x <= 0).sum())
    return dict(
        batch=float(w["matched"]),
        own=s.mean(),
        cross=x.mean(),
        raw=x.mean() / s.mean() if s.mean() > EPS else None,
        ratio=w["mean"].mean(),
        high=w["high"].mean(),
        low=w["low"].mean(),
        gap=w["divergence"].mean(),
        strength=w["strength"].mean(),
        votes=int(w["vote"].sum()),
        neg=neg,
        sd=x.std(ddof=1),
        unanimous=int(neg in (0, 4)),
        agree=1 - neg * (4 - neg) / 6,
        **{f"x{k}": v for k, v in enumerate(x)},
        **{f"r{k}": v for k, v in enumerate(w["mean"])},
    )


def triggers(w):
    stats = statistics(w)
    votes = w["vote"]
    checks = dict(
        cross=stats["cross"] <= 0,
        ratio=stats["ratio"] <= 0,
        raw=stats["raw"] is not None and stats["raw"] <= 0,
        divergence=w["high"].mean() <= 0 and w["low"].mean() > 0 and w["own"][:, 2:].mean() > 0,
        stable=stats["neg"] >= 3,
        joint=stats["votes"] >= 3,
        first_two=votes[:2].all(),
        last_two=votes[2:].all(),
    )
    checks.update({f"draw{k}": v for k, v in enumerate(votes)})
    checks.update({f"cross_{t}": v <= 0 for t, v in zip(TIMES, w["cross"].mean(0))})
    return {k: bool(v and w["matched"] > 0) for k, v in checks.items()}


def choose(signals, interval, limit=END):
    """Absent observations break a streak. No future sample can revoke a confirmed decision."""
    last = None
    for step in range(200, limit + 1, interval):
        if signals.get(step, False):
            if last is not None:
                return last, step, True
            last = step
        else:
            last = None
    return limit, limit, False


def samples(events, step, width, interval):
    if interval == 100:
        return [
            pair[-1]
            for end in (step - 50, step)
            if (pair := [e for e in events if end - 50 < e["end"] <= end])
        ]
    return [e for e in events if step - width < e["end"] <= step]


def candidates(events, n, interval, width, base):
    flags = {}
    history = []
    details = []
    by_time = []
    for end in range(200, END + 1, interval):
        sub = samples(events, end, width, interval)
        if not sub:
            continue
        w = window(sub, n)
        history.append((end, w["strength"].mean()))
        info = dict(**base, step=end, observations=len(sub), last=sub[-1]["step"])
        details.append(dict(**info, **statistics(w)))
        for j, t in enumerate(TIMES):
            x = w["cross"][:, j]
            s = w["own"][:, j]
            by_time.append(
                dict(
                    **info,
                    t=t,
                    own=s.mean(),
                    cross=x.mean(),
                    sd=x.std(ddof=1),
                    ratio=w["ratio"][:, j].mean(),
                    raw=x.mean() / s.mean() if s.mean() > EPS else None,
                    negative=int((x <= 0).sum()),
                    **{f"x{k}": v for k, v in enumerate(x)},
                )
            )
        for method, alarm in triggers(w).items():
            flags.setdefault(method, {})[end] = alarm
    require(len(history) > 0, "No eligible windows")
    selections = {k: choose(v, interval) for k, v in flags.items()}
    cumulative = np.cumsum([v for _, v in history])
    selections["cumulative"] = (history[cumulative.argmax()][0], END, False)
    if interval == 100:
        for k in SPARSE:
            choice = (800, 800, False)
            for step in range(200, 801, 200):
                sub = [e for e in events if step - 50 < e["end"] <= step]
                if not sub:
                    continue
                w = window(sub[-1:], n, k == "lean")
                alarm = bool(w["vote"][:2].all()) if k == "lean" else w["vote"].sum() >= 3
                if alarm and w["matched"] > 0:
                    choice = (step, step, True)
                    break
            selections[k] = choice
    return details, by_time, selections


def freeze(root):
    jobs = read(root / "bank/plan.json")
    require(
        len(jobs) == 28
        and len(set(j["group"] for j in jobs)) == 28
        and {x["group"] for x in jobs if x["dense"]} == set(DENSE),
        "Incomplete panel",
    )
    curves, phases, choices, costs = [], [], [], []
    weights = {}
    for seed in SEEDS:
        for j in jobs:
            events, stages, cost = validated(root, j, seed)
            meta = dict(seed=seed, group=j["group"], index=j["index"])
            weights[f"{seed}-{j['index']}"] = stages
            costs.append(dict(**meta, **cost))
            panels = [("main", 100, 100)]
            if j["dense"]:
                panels.extend([("dense30", 10, 30), ("dense50", 10, 50)])
            for name, interval, width in panels:
                base = dict(**meta, panel=name)
                summary, times, picks = candidates(events, len(j["ids"]), interval, width, base)
                curves.extend(summary)
                phases.extend(times)
                for method, (s, end, trigger) in picks.items():
                    choices.append(
                        dict(
                            **base,
                            method=method,
                            selected=s,
                            cost=end,
                            alarm=int(trigger),
                            weight=stages[str(s)],
                        )
                    )
    with staged_dir(root / "locked") as out:
        for name, rows in (("curve", curves), ("times", phases), ("choices", choices), ("cost", costs)):
            write_csv(out / (name + ".csv"), rows)
        atomic_json(out / "weights.json", weights)
        atomic_json(
            out / "seal.json",
            dict(
                selector=digest(Path(__file__)),
                manifest=digest(root / "bank/plan.json"),
                protocol={p: digest(root / "checks" / p) for p in ("design.txt", "analysis.txt")},
                files={p.name: digest(p) for p in sorted(out.iterdir())},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    freeze(p.parse_args().root)
