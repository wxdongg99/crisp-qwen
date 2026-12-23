"""Post-hoc diagnostics. These tables cannot feed the Q1-Q3 or LAR selectors."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, write_csv, staged_dir
from research.t2i.t2i_gain_analysis import data, grouped, signs, association
from research.t2i.t2i_gain_bank import END, TIMES
from research.t2i.t2i_window_controls import verify, control_key
from research.t2i.t2i_window_select import PRIMARY, precompute
from research.t2i.t2i_window_train import dense_records


def checked(root, out):
    d = read(out / "score.json")
    require(
        d["seal"] == verify(root)[0]
        and d["controls"] == control_key(root)
        and all(digest(out / name) == v for name, v in d["files"].items()),
        "Broken post-hoc score",
    )


def future_limit(steps, loss, start):
    """An optimistic bound with full knowledge of future validation, never an eligible method."""
    idx = np.flatnonzero(steps >= start)
    j = idx[loss[idx].argmin()] if len(idx) else len(steps) - 1
    return int(steps[j]), 100 * (loss[j] / loss.min() - 1)


def gate_bounds(rows, labels, ranks):
    for r in rows:
        if r["method"] != "rank_only":
            continue
        seed, g, grid, w = r["seed"], r["group"], int(r["grid"]), int(r["width"])
        s = np.arange(200, END + 1, grid)
        loss = np.asarray([labels[seed, g, i]["mse"] for i in s])
        gate = int(r["gate"] or END)
        stable = [ranks[seed, g, i]["stable"] for i in s if gate < i <= gate + 200]
        values = {}
        for k, wait in (("gate", 0), ("one", w), ("two", 2 * w)):
            pos, error = future_limit(s, loss, gate + wait)
            values[k + "_step"] = pos
            values[k + "_excess"] = error
        yield dict(
            seed=int(seed),
            group=g,
            grid=grid,
            width=w,
            best=int(r["best"]),
            gate=gate,
            opened=int(bool(r["gate"])),
            rank=ranks[seed, g, gate]["rank"],
            stable_next200=np.mean(stable) if stable else None,
            **values,
        )


def gate_summary(bounds):
    for (seed, grid, w), rows in grouped(bounds, ["seed", "grid", "width"]).items():
        gates = np.asarray([r["gate"] for r in rows])
        best = np.asarray([r["best"] for r in rows])
        p = [r["stable_next200"] for r in rows if r["stable_next200"] is not None]
        row = dict(
            seed=seed,
            grid=grid,
            width=w,
            n=len(rows),
            gate_median=np.median(gates),
            opened=sum(r["opened"] for r in rows),
            best_before=int((best < gates).sum()),
            best_before_full=int((best < gates + w).sum()),
            stable_next200=np.mean(p) if p else None,
            persists=sum(x == 1 for x in p),
            checkable=len(p),
        )
        for k in ("gate", "one", "two"):
            x = np.array([r[k + "_excess"] for r in rows])
            row[k + "_mean"] = x.mean()
            row[k + "_within5"] = int((x <= 5).sum())
        yield row


def corr(x, y):
    if len(x) < 3 or np.ptp(x) < 1e-14 or np.ptp(y) < 1e-14:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def event_table(signals, loss):
    """Positive improvements point down the MSE curve. Endpoints must be observed on the same grid."""
    lookup = {(r["seed"], r["group"], r["grid"], r["width"], r["step"]): r for r in signals}
    for r in signals:
        seed, g, gap, w, s = (r[k] for k in ("seed", "group", "grid", "width", "step"))
        for h in sorted({w, 100}):
            f = lookup.get((seed, g, gap, h, s + h))
            if not f:
                continue
            left, right = loss[seed, g, s], loss[seed, g, s + h]
            yield dict(
                seed=seed,
                group=g,
                grid=gap,
                width=w,
                step=s,
                horizon=h,
                **{
                    k: r[k]
                    for k in (
                        "rank",
                        "gain",
                        "total",
                        "balanced",
                        "snr",
                        "cos",
                        "movement",
                        "own",
                        "t875",
                        "t625",
                        "t375",
                        "t125",
                    )
                },
                next_X=f["gain"],
                improvement=np.log(left["mse"] / right["mse"]),
                **{f"next{t}": np.log(left[f"t{t}"] / right[f"t{t}"]) for t in TIMES},
            )


def leads(events, online):
    """Within-track Spearman and rank correlation after removing shared time effects."""
    for (seed, gap, w, h), rows in grouped(events, ["seed", "grid", "width", "horizon"]).items():
        dense = online or gap == 10
        pairs = [
            (k, target)
            for k in ("rank", "gain", "total", "balanced", "snr", "cos", "movement", "own")
            for target in ("next_X", "improvement")
        ]
        pairs.extend((f"t{t}", f"next{t}") for t in TIMES)
        for k, target in pairs:
            parts = defaultdict(dict)
            for r in rows:
                if r[k] == "":
                    continue
                g = r["group"]
                product = "pooled4" if dense else g.split("/")[0]
                parts[product].setdefault(g, {})[r["step"]] = r[k], r[target]
            a, b = [], []
            for curves in parts.values():
                steps = sorted(set.intersection(*(set(c) for c in curves.values())))
                if len(steps) < 3:
                    continue
                x, y = np.array([[c[s] for s in steps] for c in curves.values()]).transpose(2, 0, 1)
                for i, j in zip(x, y):
                    c = corr(rankdata(i), rankdata(j))
                    if c is not None:
                        a.append(c)
                if len(x) > 1:
                    c = association(x, y)
                    if c is not None:
                        b.append(c)
            if len(a) < (4 if dense else 28):
                continue
            yield dict(
                seed=int(seed),
                grid=int(gap),
                width=int(w),
                horizon=int(h),
                metric=k,
                target=target,
                tracks=len(a),
                raw=np.mean(a),
                positive=sum(c > 0 for c in a),
                blocks=len(b),
                adjusted=np.mean(b) if b else None,
            )


def noise(signals):
    for (seed, grid, w), rows in grouped(signals, ["seed", "grid", "width"]).items():
        x = np.array([[q[f"noise{i}"] for i in range(4)] for q in rows])
        y = [r["snr"] for r in rows if r["snr"] != ""]
        z = [r["cos"] for r in rows if r["cos"] != ""]
        yield dict(
            seed=int(seed),
            grid=int(grid),
            width=int(w),
            windows=len(rows),
            n_min=min(int(r["n"]) for r in rows),
            n_mean=np.mean([r["n"] for r in rows]),
            n_max=max(int(r["n"]) for r in rows),
            snr_count=len(y),
            cos_count=len(z),
            weak=np.mean(np.array(y) <= 0.1) if y else None,
            turn=np.mean(np.array(z) <= 0) if z else None,
            **signs(x),
        )


def robustness(rows, labels):
    """Do ranking conclusions depend on one stochastic validation draw or held mask?"""
    metrics = ["mse"] + [f"draw{i}" for i in range(4)] + [f"image{i}" for i in range(3)]
    for (seed, grid, g), group in grouped(rows, ["seed", "grid", "group"]).items():
        steps = np.arange(200, END + 1, int(grid))
        cases = [
            r
            for r in group
            if r["width"] == 100 and r["method"] in (PRIMARY, "Q2", "LAR_current", "fixed500")
        ]
        for k in metrics:
            y = np.array([labels[seed, g, s][k] for s in steps])
            other = (3 if k.startswith("image") else 4) * np.array(
                [labels[seed, g, s]["mse"] for s in steps]
            ) - y
            picks = {r["method"]: r["selected"] for r in cases}
            if k != "mse":
                picks["oracle_other"] = steps[other.argmin()]
            for name, step in picks.items():
                v = labels[seed, g, step][k]
                yield dict(
                    seed=int(seed),
                    grid=int(grid),
                    group=g,
                    metric=k,
                    method=name,
                    best=int(steps[y.argmin()]),
                    selected=int(step),
                    excess=100 * (v / y.min() - 1),
                )


def stepwise(root):
    """Record the availability and dependence of individual updates. Full-batch hits stay missing."""
    jobs = read(root / "bank/plan.json")
    for key, receipt in read(root / "locked/receipts.json").items():
        seed, i = map(int, key.split("-"))
        job = jobs[i]
        n = len(job["ids"])
        probes, _, record = dense_records(root, job, seed)
        require(receipt == record, "Changed AdamW trace")
        steps, x, _, log = precompute(probes, n)
        pos = {s: j for j, s in enumerate(steps)}
        for e in probes:
            s = e["step"]
            rest = sorted(set(range(n)) - set(e["used"]))
            delta, relative, balanced = None, None, None
            if rest:
                delta = float(
                    (np.array(e["before"])[:, rest, :] - np.array(e["after"])[:, rest, :]).mean()
                )
                relative = x[pos[s]].mean()
                balanced = np.nanmean(log[pos[s]])
            yield dict(
                seed=seed,
                group=job["group"],
                step=s,
                templates=n,
                excluded=len(rest),
                gain=relative,
                absolute=delta,
                log_gain=balanced,
                **{f"t{t}": x[pos[s], :, j].mean() if rest else None for j, t in enumerate(TIMES)},
                seconds=e["total_seconds"],
            )


def serial(updates):
    for (seed, g), rows in grouped(updates, ["seed", "group"]).items():
        vec = np.array([r["gain"] if r["gain"] is not None else np.nan for r in rows])
        keep = np.isfinite(vec)
        ok = keep[:-1] & keep[1:]
        yield dict(
            seed=seed,
            group=g,
            n=len(rows),
            observed=int(keep.sum()),
            missing=int((~keep).sum()),
            lag1=corr(vec[:-1][ok], vec[1:][ok]),
            lag_pairs=int(ok.sum()),
            mean=np.nanmean(vec),
            dispersion=np.nanstd(vec, ddof=1),
            positive=np.mean(vec[keep] > 0),
            abs_agree=np.mean(
                [np.sign(r["absolute"]) == np.sign(r["gain"]) for r in rows if r["gain"] is not None]
            ),
        )


def recency(source, root):
    """A probe edge is (optimizer step, excluded unique source), not a distinct example."""
    jobs = read(source / "bank/plan.json")
    for tag, receipt in read(root / "locked/receipts.json").items():
        folder = source / "observations" / tag
        seed, i = map(int, tag.split("-"))
        require(receipt["receipt"] == digest(folder / "done.json"), "Changed trajectory")
        done = read(folder / "done.json")
        require(
            all(digest(folder / f) == done["files"][f] for f in ("signals.json", "trace.json")),
            "Changed probes",
        )
        events = {r["step"]: r for r in read(folder / "signals.json")["signals"]}
        n = len(jobs[i]["ids"])
        last = np.zeros(n, int)
        elapsed = []
        for j in read(folder / "trace.json")["updates"]:
            s = j["step"]
            ids = sorted(set(j["src"]))
            if s in events and s > 200:
                require(events[s]["used"] == ids, "Misaligned exclusion")
                elapsed.extend(s - last[q] if last[q] else np.inf for q in range(n) if q not in ids)
            last[ids] = s
        x = np.array(elapsed)
        yield dict(
            seed=seed,
            group=jobs[i]["group"],
            templates=n,
            edges=len(x),
            unseen=int(np.isinf(x).sum()),
            median=np.median(x),
            max_gap=x.max(),
            **{f"within{k}": int((x <= k).sum()) for k in (1, 2, 5, 10, 50)},
        )


def decompose(events, n, width):
    """Telescoping log improvements on the whole bank, split by membership at the real update."""
    losses = np.array([events[0]["before"]] + [e["after"] for e in events])
    endpoints = np.log(losses).mean((1, 3))
    increments = endpoints[:-1] - endpoints[1:]
    inside = np.zeros_like(increments, dtype=bool)
    for i, e in enumerate(events):
        require(e["step"] == i + 1 and np.array_equal(e["before"], losses[i]), "Unmatched endpoint")
        inside[i, e["used"]] = True
    require(len(events) % width == 0 and increments.shape[1] == n, "Incomplete block")
    for end in range(width, len(events) + 1, width):
        start = end - width
        block = increments[start:end]
        used = inside[start:end]
        direct = block[used].sum() / n
        transfer = block[~used].sum() / n
        net = (endpoints[start] - endpoints[end]).mean()
        require(abs(net - direct - transfer) < 1e-10, "Transfer accounting mismatch")
        yield dict(
            width=width,
            start=start,
            step=end,
            direct=direct,
            transfer=transfer,
            net=net,
            excluded=int((~used).sum()),
            oppose=int(direct * transfer < 0),
            offset=int(direct > 0 and transfer < 0),
        )


def accounting(root):
    for tag in read(root / "locked/receipts.json"):
        signal = read(root / "observations" / tag / "signals.json")
        for w in (50, 100, 200):
            for row in decompose(signal["signals"], len(signal["ids"]), w):
                yield dict(seed=signal["seed"], group=signal["group"], **row)


def shared_bound(labels):
    """Diagnose seed dependence after scoring. These hindsight oracles are unavailable to selectors."""
    for (g,), rows in grouped(list(labels.values()), ["group"]).items():
        seeds = sorted({r["seed"] for r in rows})
        observed = sorted({int(r["step"]) for r in rows})
        for gap in [100, 10] if len(observed) > 9 else [100]:
            s = np.arange(200, END + 1, gap)
            losses = np.array([[labels[seed, g, k]["mse"] for k in s] for seed in seeds])
            regret = 100 * (losses / losses.min(1, keepdims=True) - 1)
            a, b = regret.argmin(1)
            j = regret.mean(0).argmin()
            yield dict(
                group=g,
                grid=gap,
                seed_a=int(seeds[0]),
                seed_b=int(seeds[1]),
                best_a=s[a],
                best_b=s[b],
                gap=abs(s[a] - s[b]),
                a_on_b=regret[1, a],
                b_on_a=regret[0, b],
                shared_best=s[j],
                best_common_error=regret.mean(0)[j],
                both_within5=int((regret.max(0) <= 5).any()),
            )


def run(root, out, source):
    checked(root, out)
    online = verify(root)[1]

    def keyed(path):
        return {(r["seed"], r["group"], r["step"]): r for r in data(path)}

    loss = keyed(out / "loss.csv")
    ranks = keyed(root / "locked/rank.csv")
    signals = data(root / "locked/signals.csv")
    rows = data(out / "selected.csv")
    bounds = list(gate_bounds(rows, loss, ranks))
    events = list(event_table(signals, loss))
    tables = dict(
        bounds=bounds,
        recency=recency(source, root),
        seeds=shared_bound(loss),
        limits=gate_summary(bounds),
        noise=noise(signals),
        forecast=leads(events, online),
        sensitivity=robustness(rows, loss),
        events=events,
    )
    if online:
        updates = list(stepwise(root))
        tables.update(updates=updates, dependence=serial(updates), accounting=accounting(root))
    with staged_dir(root / "analysis") as dest:
        for k, values in tables.items():
            write_csv(dest / (k + ".csv"), list(values))
        atomic_json(
            dest / "audit.json",
            dict(
                score=digest(out / "score.json"),
                files={p.name: digest(p) for p in sorted(dest.iterdir())},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("source", type=Path)
    run(**vars(p.parse_args()))
