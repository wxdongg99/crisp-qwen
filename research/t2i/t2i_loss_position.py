"""Predict the earliest validation minimum from a causal, training-only probe history.

One complete product is kept out per fold. No target loss enters either the
predictor or its screening step. All decisions are written before scoring.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest

STEPS = np.arange(200, 1001, 100)
VARIANTS = ("level", "speed", "magnitude", "acceleration")
FAMILIES = ("layer", "band", "other", "all")
SHRINK = 0.25


def causal(series, names):
    """The first observation only supplies history. Never backfill it from the second one."""
    x = np.asarray(series, float)
    require(x.ndim == 3 and len(names) == x.shape[-1], "Unexpected feature array")
    speed = np.diff(x, axis=1)
    acc = np.diff(speed, axis=1, prepend=np.full_like(speed[:, :1], np.nan))
    return np.concatenate([x[:, 1:], speed, abs(speed), acc], axis=-1), [
        f"{op}/{name}" for op in VARIANTS for name in names
    ]


def families(names):
    layer = np.array(
        [s.startswith(("early", "mid", "late", "total", "b0", "b1", "b2", "b3")) for s in names]
    )
    band = np.array([s.startswith(("early", "mid", "late", "total")) for s in names])
    other = ~(layer | np.isin(names, ["lar", "fg_lar"]))
    return {
        k: np.flatnonzero(np.tile(v, len(VARIANTS)))
        for k, v in zip(FAMILIES, [layer, band, other, np.ones(len(names), bool)])
    }


def first_crossing(prob):
    """Return a zero-based index. Crossing at the last inspection and no warning both spend the budget."""
    require(prob.ndim == 2 and np.isfinite(prob).all(), "Bad forecast")
    return np.where((prob >= 0.5).any(1), (prob >= 0.5).argmax(1), prob.shape[1] - 1)


def ratio(num, den):
    return np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 1e-13)


def adjusted(x, y):
    """Correlation after removing the mean across defects at every step within a product."""
    a = x - x.mean(0)
    b = y - y.mean(0)
    return ratio(np.einsum("ntf,nt->f", a, b), np.sqrt((a * a).sum(axis=(0, 1)) * (b * b).sum()))


def screen(x, y, products):
    """All of these arrays must be from the training fold."""
    groups = np.unique(products)
    panel = np.array([adjusted(x[products == g], y[products == g]) for g in groups])
    corr = panel.mean(0)
    support = (panel * corr > 0).sum(0)
    chosen = []
    columns = x.reshape(-1, len(corr))
    norm = np.linalg.norm(columns, axis=0)
    for i in np.argsort(-abs(corr), kind="stable"):
        if abs(corr[i]) < 0.10:
            break
        if 3 * support[i] < 2 * len(groups):
            continue
        if any(abs(columns[:, i] @ columns[:, j]) >= 0.85 * norm[i] * norm[j] for j in chosen):
            continue
        chosen.append(int(i))
        if len(chosen) == 6:
            break
    return chosen, corr


@dataclass
class Model:
    ids: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    prior: np.ndarray
    coef: np.ndarray
    corr: np.ndarray


def standardized(x, mean, scale):
    return np.where(np.isfinite(x), np.clip((x - mean) / scale, -4.0, 4.0), 0.0)


def fit(x, loss, products, indices, filtering):
    require(
        x.shape[:2] == loss.shape and len(products) == len(x) and np.all(loss > 0),
        "Invalid training panel",
    )
    y = (np.arange(loss.shape[1]) >= loss.argmin(1)[:, None]).astype(float)
    prior = y.mean(0)
    v = x[:, :, indices]
    center = ratio(np.nansum(v, 0), np.isfinite(v).sum(0))
    scale = np.sqrt(np.mean(np.where(np.isfinite(v), v - center, 0.0) ** 2, axis=(0, 1)))
    scale = np.where(scale > 1e-12, scale, 1.0)
    z = standardized(v, center, scale)
    ids, corr = screen(z, y, products) if filtering else (np.arange(len(indices)), np.zeros(len(indices)))
    ids = np.array(ids, dtype=int)
    design = z[:, :, ids].reshape(y.size, len(ids))
    ridge = y.size * SHRINK
    target = (y - prior).ravel()
    if len(ids) > y.size:
        coef = design.T @ np.linalg.solve(design @ design.T + np.eye(y.size) * ridge, target)
    elif len(ids):
        coef = np.linalg.solve(design.T @ design + np.eye(len(ids)) * ridge, design.T @ target)
    else:
        coef = np.empty(0)
    return Model(indices[ids], center[:, ids], scale[ids], prior, coef, corr[ids])


def predict(model, x):
    z = standardized(x[:, :, model.ids], model.center, model.scale)
    return np.clip(model.prior + z @ model.coef, 0.0, 1.0)


def load(panel):
    require(digest(panel / "panel.npz") == read(panel / "evidence.json")["panel"], "Panel changed")
    with np.load(panel / "panel.npz", allow_pickle=False) as f:
        return dict(f)


def freeze(panel, out):
    data = load(panel)
    x, names = causal(data["features"], data["names"])
    groups = data["groups"]
    dense = data["dense_groups"]
    dense_x, _ = causal(data["dense_features"][:, 9::10], data["names"])
    products = np.array([g.split("/")[0] for g in groups])
    require(set(dense) <= set(groups) and x.shape[:2] == (28, 9), "Unexpected study size")
    decisions = {
        g: dict(fixed500=500, fixed1000=1000, prior_joint=int(step))
        for g, step in zip(groups, data["old"])
    }
    checks = {g: {} for g in dense}
    predictions = []
    chosen = []
    for p in np.unique(products):
        held = products == p
        train_y = data["loss"][~held]
        fold = groups[held]
        for g in fold:
            decisions[g]["age_regret"] = int(STEPS[(train_y / train_y.min(1)[:, None]).mean(0).argmin()])
        for family, ids in families(data["names"]).items():
            for filtering in (False, True):
                method = family + ("_screen" if filtering else "_raw")
                model = fit(x[~held], train_y, products[~held], ids, filtering)
                prob = predict(model, x[held])
                for i, g in enumerate(fold):
                    decisions[g]["age"] = int(STEPS[first_crossing(model.prior[None])[0]])
                    decisions[g][method] = int(STEPS[first_crossing(prob[i : i + 1])[0]])
                    for j, step in enumerate(STEPS):
                        predictions.append(
                            dict(group=g, method=method, step=step, score=prob[i, j], age=model.prior[j])
                        )
                if filtering:
                    for idx, c, b in zip(model.ids, model.corr, model.coef):
                        chosen.append(
                            dict(held_product=p, method=method, feature=names[idx], r=c, coef=b)
                        )
                if family in ("layer", "band"):
                    for i, g in enumerate(dense):
                        if g in fold:
                            checks[g][method] = int(
                                STEPS[first_crossing(predict(model, dense_x[i : i + 1]))[0]]
                            )
                            checks[g]["age"] = decisions[g]["age"]
    with staged_dir(out) as stage:
        atomic_json(stage / "stops.json", dict(original=decisions, replay=checks))
        write_csv(stage / "features.csv", chosen)
        write_csv(stage / "probabilities.csv", predictions)
        atomic_json(
            stage / "lock.json",
            dict(
                panel=digest(panel / "panel.npz"),
                model=digest(__file__),
                files={p.name: digest(p) for p in sorted(stage.iterdir())},
            ),
        )


def locked(panel, out):
    record = read(out / "lock.json")
    require(
        record["panel"] == digest(panel / "panel.npz")
        and record["model"] == digest(__file__)
        and all(digest(out / k) == v for k, v in record["files"].items()),
        "Unverified model or decisions",
    )
    return read(out / "stops.json")


def assess(groups, loss, steps, decisions):
    rows = []
    summary = []
    for method in decisions[groups[0]]:
        chosen = np.array([decisions[g][method] for g in groups])
        idx = np.searchsorted(steps, chosen)
        require(np.array_equal(steps[idx], chosen), "Unknown stop")
        target = steps[loss.argmin(1)]
        errors = chosen - target
        gap = 100 * (loss[np.arange(len(loss)), idx] / loss.min(1) - 1)
        for i, g in enumerate(groups):
            rows.append(
                dict(
                    group=g,
                    method=method,
                    best_step=target[i],
                    stop=chosen[i],
                    difference=errors[i],
                    excess_pct=gap[i],
                    minimum=loss[i].min(),
                    loss=loss[i, idx[i]],
                )
            )
        summary.append(
            dict(
                method=method,
                n=len(loss),
                exact=sum(errors == 0),
                within100=sum(abs(errors) <= 100),
                early=sum(errors < 0),
                late=sum(errors > 0),
                mae=abs(errors).mean(),
                mean_stop=chosen.mean(),
                excess_pct=gap.mean(),
                median_excess_pct=np.median(gap),
                within1pct=sum(gap <= 1.0),
            )
        )
    return rows, summary


def score(panel, decisions, out):
    data = load(panel)
    choices = locked(panel, decisions)
    out.mkdir(parents=True, exist_ok=True)
    for name, g, loss, steps in [
        ("original", data["groups"], data["loss"], STEPS),
        (
            "replay",
            data["dense_groups"],
            data["dense_draws"][:, 19:].mean((2, 3)),
            np.arange(200, 1001, 10),
        ),
    ]:
        rows, summary = assess(g, loss, steps, choices[name])
        write_csv(out / (name + "-stops.csv"), rows)
        write_csv(out / (name + "-summary.csv"), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["freeze", "score"])
    p.add_argument("panel", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.task == "freeze":
        freeze(args.panel, args.lock)
    else:
        score(args.panel, args.lock, args.out)
