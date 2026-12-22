"""Retrospective held-product-out early warning, with fixed threshold and explicit false alarms."""

import argparse
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import require, write_csv
from research.t2i.t2i_loss_position import SHRINK, standardized
from research.t2i.t2i_phase_stats import STEPS, DENSE, SIGMA, CHANNELS, features, panel


def windows(x, y, steps, h):
    """Forecast a sustained 2% rise relative to the best SO FAR, not the final minimum."""
    require(x.shape[:2] == y.shape and len(steps) == y.shape[1] and h >= 1, "Invalid horizon")
    i = np.arange(2 * h, len(steps) - 2 * h)
    floor = np.minimum.accumulate(y, axis=1)[:, i]
    mask = y[:, i] <= 1.02 * floor
    event = np.minimum.reduce([y[:, i + offset] for offset in range(h, 2 * h + 1)]) >= 1.02 * floor
    age = np.broadcast_to(steps[i] / 1000, mask.shape)

    def differences(z):
        speed = z[:, i] - z[:, i - h]
        return speed, speed - (z[:, i - h] - z[:, i - 2 * h])

    history = np.stack([age, age**2, np.log(y[:, i] / floor), *differences(np.log(y))], axis=2)
    signals = np.concatenate(differences(x), axis=2)
    g, k = np.nonzero(mask)
    return (
        g,
        steps[i[k]],
        event[mask].astype(float),
        np.concatenate((history[mask], signals[mask]), axis=1),
    )


def estimate(x, y, train):
    """Fit only on the other products. Screen changes against residuals of the age model."""
    center = x[train].mean(0)
    scale = x[train].std(0)
    z = standardized(x, center, np.where(scale < 1e-12, 1.0, scale))
    rate = y[train].mean()

    def score(ids):
        a = z[train][:, ids]
        b = np.linalg.solve(a.T @ a + len(a) * SHRINK * np.eye(len(ids)), a.T @ (y[train] - rate))
        return (rate + z[:, ids] @ b).clip(0, 1)

    age = score([0, 1])
    delta = y[train] - age[train]
    lar = z[train, 5:]
    coeff = (delta - delta.mean()) @ lar / np.maximum(1e-12, np.linalg.norm(lar, axis=0))
    top = np.argsort(-np.abs(coeff), kind="stable")[:6]
    names = [("v/" if j < len(CHANNELS) else "a/") + CHANNELS[j % len(CHANNELS)] for j in top]
    ids = (top + 5).tolist()
    return dict(
        age=age, lar=score([0, 1] + ids), loss=score(list(range(5))), joint=score(list(range(5)) + ids)
    ), names


def fold(x, y, names, steps, h, t):
    group, s, event, xx = windows(x, y, steps, h)
    products = np.array([g.split("/")[0] for g in names])[group]
    for cat in np.unique(products):
        fit = products != cat
        require(fit.sum() > 0, "Empty training fold")
        scores, top = estimate(xx, event, fit)
        for i in np.flatnonzero(~fit):
            yield dict(
                t=t,
                group=names[group[i]],
                step=s[i],
                target=s[i] + h * (steps[1] - steps[0]),
                event=int(event[i]),
                **{k: a[i] for k, a in scores.items()},
                chosen=" ".join(top),
            )


def summary(rows, method):
    from scipy.stats import rankdata

    y = np.array([r["event"] for r in rows], bool)
    score = np.array([r[method] for r in rows])
    flag = score >= 0.5
    n, m = y.sum(), (~y).sum()
    auc = (rankdata(score)[y].sum() - n * (n + 1) / 2) / (n * m) if n * m else None
    return dict(
        rule=method,
        n=len(y),
        positives=n,
        tp=sum(flag & y),
        fp=sum(flag & ~y),
        miss=sum(~flag & y),
        auc=auc,
        brier=np.mean((score - y) ** 2),
    )


def run(root, out):
    d = panel(root)
    rows = []
    totals = []
    for dense, h in ((False, 1), (True, 1), (True, 3), (True, 5)):
        steps = DENSE if dense else STEPS
        groups = d["dense_groups" if dense else "groups"]
        ys = d["dense_draws"][:, 19:].mean(2) if dense else d["draw4"].mean(2)
        length = h * (steps[1] - steps[0])
        batch = []
        for i, t in enumerate(SIGMA):
            batch.extend(fold(features(d, t, dense), ys[:, :, i], groups, steps, h, t))
        rows.extend(dict(h=length, **a) for a in batch)
        for t in (*SIGMA, "all"):
            part = [a for a in batch if a["t"] == t or t == "all"]
            for key in ("age", "lar", "loss", "joint"):
                totals.append(dict(h=length, t=t, **summary(part, key)))
    write_csv(out / "forecasts.csv", rows)
    write_csv(out / "alerts.csv", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
