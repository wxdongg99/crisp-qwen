"""Noise-matched residual rank associations and sustained validation rebounds."""

import argparse
from pathlib import Path

import numpy as np
from crisp_qwen.core.io import require, read, write_csv
from research.t2i.t2i_loss_panel import SIGMA
from research.t2i.t2i_loss_position import load, STEPS

TESTS = ("level", "speed", "accel", "lead_speed", "lead_accel")
DENSE = np.arange(200, 1001, 10)
CHANNELS = [
    f"{layer}_{proj}"
    for layer in ("total", "early", "mid", "late", *(f"b{i:02d}" for i in range(32)))
    for proj in "qkvo"
]


def panel(root):
    from research.t2i.t2i_loss_recheck import replay

    d = load(root / "panel")
    draws, receipt = replay(root / "panel", root / "repeat", d["groups"])
    require(receipt == read(root / "report/replay.json")["sha"], "Unverified repeated draws")
    d["draw4"] = draws.mean(3)
    d["products"] = np.array([g.split("/")[0] for g in d["groups"]])
    return d


def features(d, t, dense=False):
    names = d["names"].tolist()
    a = d["dense_features"][:, 19:] if dense else d["features"][:, 1:]
    x = a[:, :, [names.index(f"{k}_{t}") for k in CHANNELS]]
    require(x.shape == ((4, 81, 144) if dense else (28, 9, 144)) and np.isfinite(x).all(), "Invalid LAR")
    return x


def series(x, y, h):
    """Backward differences. A leading observation uses no values in the target interval."""
    dx = x[:, h:] - x[:, :-h]
    dy = np.log(y[:, h:] / y[:, :-h])
    ax = dx[:, h:] - dx[:, :-h]
    ay = dy[:, h:] - dy[:, :-h]
    return ((x, y), (dx, dy), (ax, ay), (dx[:, :-h], dy[:, h:]), (ax[:, :-h], dy[:, 2 * h :]))


def corr(x, y, products, h=1, repeats=0):
    from research.t2i.t2i_loss_signals import kernel

    cats = np.unique(products)
    rng = np.random.default_rng(20261222)
    observed = []
    null = np.zeros((repeats, len(TESTS) * x.shape[-1]))
    for category in cats:
        use = products == category
        k = np.concatenate([kernel(a, b) for a, b in series(x[use], y[use], h)], -1)
        observed.append(np.einsum("iif->f", k).reshape(len(TESTS), -1))
        if repeats:
            n = int(use.sum())
            perm = np.argsort(rng.random((repeats, n)), axis=1)
            ops = np.zeros((repeats, n, n))
            ops[np.arange(repeats)[:, None], np.arange(n), perm] = 1.0
            null += ops.reshape(repeats, -1) @ np.nan_to_num(k).reshape(n * n, -1)
    avg = np.mean(observed, 0)
    signs = np.sum(np.array(observed) * avg > 0, axis=0)
    peak = np.abs(null[:, np.isfinite(avg).ravel()]).max(1, initial=0.0) / len(cats)
    return avg, signs, peak


def signals(d, repeats=3999):
    records = []
    maxima = []
    for j, t in enumerate(SIGMA):
        x = features(d, t)
        y = d["draw4"][:, :, :, j]
        r, count, peak = corr(x, y.mean(2), d["products"], repeats=repeats)
        maxima.append(peak)
        dx = features(d, t, True)
        dy = d["dense_draws"][:, 19:, :, j].mean(2)
        variants = {
            "seed0": corr(x, y[:, :, 0], d["products"])[0],
            "other3": corr(x, y[:, :, 1:].mean(2), d["products"])[0],
        }
        for h in (1, 3, 5):
            variants[f"dense{10 * h}"] = corr(dx, dy, np.zeros(4), h)[0]
        for k, op in enumerate(TESTS):
            for i, name in enumerate(CHANNELS):
                records.append(
                    dict(
                        t=t,
                        channel=name,
                        op=op,
                        r=r[k, i],
                        same=count[k, i],
                        **{a: b[k, i] for a, b in variants.items()},
                    )
                )
    # Paired permutations for all four times. One family includes both bands and individual layers.
    limit = np.sort(np.max(maxima, axis=0))
    for row in records:
        r = row["r"]
        row["p"] = (
            (1 + repeats - np.searchsorted(limit, abs(r) - 1e-12)) / (1 + repeats)
            if np.isfinite(r)
            else np.nan
        )
    return records


def rebound(y, h, tol):
    """Retrospective. Earliest best, then h+1 consecutive above-threshold readings within the budget."""
    trough = int(y.argmin())
    worse = y >= (1 + tol) * y[trough]
    first = next((j for j in range(trough + 1, len(y) - h) if worse[j : j + h + 1].all()), None)
    return trough, first


def events(groups, scores, steps, h, tag, tol=0.02):
    rows = []
    for g, curves in zip(groups, scores):
        batch = []
        for t, y in zip(SIGMA, curves.T):
            best, onset = rebound(y, h, tol)
            a = dict(
                panel=tag,
                group=g,
                t=t,
                h=int(h * (steps[1] - steps[0])),
                pct=round(tol * 100),
                minimum=steps[best],
                mse=y[best],
                end_pct=100 * (y[-1] / y[best] - 1),
                onset=steps[onset] if onset is not None else None,
                confirmed=steps[onset + h] if onset is not None else None,
            )
            batch.append(a)
        for key in ("minimum", "onset"):
            low = min((a[key] for a in batch if a[key] is not None), default=None)
            n = sum(a[key] == low for a in batch)
            for a in batch:
                a[key + "_first"] = int(low is not None and a[key] == low)
                a[key + "_sole"] = a[key + "_first"] * int(n == 1)
        rows += batch
    return rows


def timings(d):
    scores = d["draw4"]
    dense = d["dense_draws"][:, 19:].mean(2)
    rows = []
    for tag, y in (
        ("all4", scores.mean(2)),
        ("seed0", scores[:, :, 0]),
        ("other3", scores[:, :, 1:].mean(2)),
    ):
        for tol in (0.01, 0.02, 0.05):
            rows.extend(events(d["groups"], y, STEPS, 1, tag, tol))
    for h in (1, 3, 5):
        for tol in (0.01, 0.02, 0.05):
            rows.extend(events(d["dense_groups"], dense, DENSE, h, "dense", tol))
    return rows


def run(root, out):
    d = panel(root)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "signals.csv", signals(d))
    write_csv(out / "timings.csv", timings(d))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
