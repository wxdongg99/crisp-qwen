"""Within-product signal analysis with whole-trajectory permutation controls."""

from pathlib import Path
import argparse

import numpy as np
from scipy.stats import rankdata

from crisp_qwen.core.io import require, write_csv
from research.t2i.t2i_loss_position import (
    STEPS,
    assess,
    causal,
    families,
    first_crossing,
    fit,
    load,
    locked,
    predict,
    ratio,
)

TESTS = ("level", "change", "lead", "lead_abs")


def panels(values, loss):
    """Loss and probes on the same grid. First column is a decision point, not warmup."""
    changes = np.diff(values, axis=1)
    target = np.diff(np.log(loss), axis=1)
    return [
        (values, loss),
        (changes, target),
        (changes[:, :-1], target[:, 1:]),
        (abs(changes[:, :-1]), target[:, 1:]),
    ]


def kernel(x, y):
    """Dot products for all possible within-product trajectory assignments."""
    a = rankdata(x, axis=1)
    b = rankdata(y, axis=1)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    denominator = np.sqrt((a * a).sum((0, 1)) * (b * b).sum())
    values = ratio(np.einsum("itf,jt->ijf", a, b), denominator)
    # A perfectly monotone proxy can have zero residual variance once age is removed.
    # That makes the correlation undefined, not zero.
    values[:, :, denominator <= 1e-13] = np.nan
    return values


def test_panel(x, y, products, repeats=3999):
    """Identical permutations for all sensors and lag definitions. Returns max-|r| corrected p."""
    rng = np.random.default_rng(20261222)
    groups = np.unique(products)
    n = x.shape[-1]
    observed = np.zeros((len(groups), len(TESTS), n))
    null = np.zeros((repeats, len(TESTS) * n))
    for j, cat in enumerate(groups):
        use = products == cat
        m = int(use.sum())
        k = np.concatenate([kernel(a, b) for a, b in panels(x[use], y[use])], axis=-1)
        observed[j] = np.einsum("iif->f", k).reshape(len(TESTS), n)
        # A permutation moves every point of a whole loss trajectory together.
        perms = np.argsort(rng.random((repeats, m)), axis=1)
        ops = np.zeros((repeats, m, m))
        ops[np.arange(repeats)[:, None], np.arange(m), perms] = 1.0
        null += ops.reshape(repeats, -1) @ np.nan_to_num(k).reshape(m * m, -1)
    cor = observed.mean(0)
    signs = (observed * cor > 0).sum(0)
    peak = np.sort(abs(null[:, np.isfinite(cor).ravel()]).max(1, initial=0.0) / len(groups))
    adjusted = (1 + repeats - np.searchsorted(peak, np.maximum(0, abs(cor) - 1e-12))) / (1 + repeats)
    adjusted[~np.isfinite(cor)] = np.nan
    return cor, signs, adjusted, observed


def basic_cor(x, y):
    a = rankdata(x, axis=1)
    b = rankdata(y, axis=1)
    a -= a.mean(1, keepdims=True)
    b -= b.mean(1, keepdims=True)
    corr = ratio((a * b[:, :, None]).sum(1), np.sqrt((a * a).sum(1) * (b * b).sum(1)[:, None]))
    return corr.mean(0)


def qualified(cor, signs, n):
    return ((abs(cor[2:]) >= 0.10) & (3 * signs[2:] >= 2 * n)).any(axis=0)


def diagnose(data, folder):
    x = data["features"][:, 1:]
    y = data["loss"]
    names = data["names"]
    products = np.array([g.split("/")[0] for g in data["groups"]])
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Missing scores")
    cor, agree, p, obs = test_panel(x, y, products)
    naive = basic_cor(x, y)
    selected = qualified(cor, agree, len(obs))
    dense = data["dense_features"][:, 19:]
    dy = data["dense_draws"][:, 19:].mean((2, 3))
    signals = []
    for i, name in enumerate(names):
        status = "weak" if abs(cor[2:, i]).max() < 0.1 else ("candidate" if selected[i] else "unstable")
        row = dict(name=name, naive=naive[i], lead_gate=status)
        for k, op in enumerate(TESTS):
            row.update({op: cor[k, i], op + "_signs": int(agree[k, i]), op + "_p": p[k, i]})
            row.update({op + "_" + cat: obs[j, k, i] for j, cat in enumerate(np.unique(products))})
        signals.append(row)
    write_csv(folder / "associations.csv", signals)
    # The four replay series have one defect per product. Remove only the shared step here.
    dense_corr = np.stack([np.einsum("iif->f", kernel(u, v)) for u, v in panels(dense, dy)])
    write_csv(
        folder / "dense-associations.csv",
        [dict(name=name, **dict(zip(TESTS, dense_corr[:, i]))) for i, name in enumerate(names)],
    )


def prune(data, folder, repeats=3999):
    """Gate channels using only the historical loss of other products."""
    raw, groups, loss = data["features"], data["groups"], data["loss"]
    products = np.array([k.split("/")[0] for k in groups])
    x, labels = causal(raw, data["names"])
    target = {g: {} for g in groups}
    gates = []
    eligibility = [dict(name=k) for k in data["names"]]
    for c in np.unique(products):
        train = products != c
        cor, signs, p, _ = test_panel(raw[train, 1:], loss[train], products[train], repeats)
        filters = dict(lead=qualified(cor, signs, 5), corrected=(p[2:] < 0.05).any(0))
        for i, flag in enumerate(filters["lead"]):
            eligibility[i][c] = int(flag)
        for family in ("layer", "all"):
            idx = families(data["names"])[family]
            for gate, good in filters.items():
                keep = idx[np.tile(good, 4)[idx]]
                for reduce in [False, True] if gate == "lead" else [False]:
                    key = family + "_" + gate + ("_six" if reduce else "")
                    if len(keep):
                        model = fit(x[train], loss[train], products[train], keep, reduce)
                        q = predict(model, x[~train])
                        ids = model.ids
                    else:
                        prior = (np.arange(9) >= loss[train].argmin(1)[:, None]).mean(0)
                        q = np.repeat(prior[None], (~train).sum(), 0)
                        ids = []
                    gates.append(
                        dict(
                            product=c,
                            method=key,
                            full=len(idx) // 4,
                            passed=len(keep) // 4,
                            n_used=len(ids),
                            shortlist=" ".join(labels[i] for i in ids) if reduce else "",
                        )
                    )
                    for g, t in zip(groups[~train], first_crossing(q)):
                        target[g][key] = int(STEPS[t])
    rows, agg = assess(groups, loss, STEPS, target)
    write_csv(folder / "ablation.csv", agg)
    write_csv(folder / "gates.csv", gates)
    for row in eligibility:
        row["folds"] = sum(row[c] for c in np.unique(products))
    write_csv(folder / "eligibility.csv", eligibility)
    # Post-hoc triage, never fed back into this panel's forecasts.
    import csv

    with (folder / "associations.csv").open() as stream:
        by_name = {r["name"]: r for r in csv.DictReader(stream)}
    deferred = []
    for row in eligibility:
        r = by_name[row["name"]]
        if row["folds"] == 0 and r["lead_gate"] == "weak":
            deferred.append(
                dict(
                    folds=0,
                    **{
                        k: r[k] for k in ("name", "change", "lead", "lead_abs", "lead_signs", "lead_gate")
                    },
                )
            )
    if deferred:
        write_csv(folder / "deferred.csv", deferred)

    write_csv(folder / "ablation-stops.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("panel", "lock", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    data = load(a.panel)
    locked(a.panel, a.lock)
    diagnose(data, a.out)
    prune(data, a.out)


if __name__ == "__main__":
    main()
