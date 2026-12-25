"""Evaluate one synthetic bank, its held-out class and the product's labelled training shapes."""

from math import comb

import numpy as np

from crisp_qwen.core.io import require
from research.t2i.t2i_shape_panel import distribution, geometry, iou, nearest_label, two_way


def expected_best(sim, draws):
    """Exact expected column maximum when choosing draws different rows without replacement."""
    n = len(sim)
    require(sim.ndim == 2 and 1 <= draws <= n, "Bad subset size")
    mass = np.array([comb(rank, draws - 1) / comb(n, draws) for rank in range(draws - 1, n)])
    return mass @ np.sort(sim, axis=0)[draws - 1 :]


def panel_summary(raw, hits, n, held, labels, group):
    """Rows in order: generated, evaluation (validation first if any), then training."""
    m = n + held
    require(
        1 < held <= n and len(raw) == len(hits) == m + len(labels) and hits.shape == (len(raw), len(raw)),
        "panel size",
    )
    sim = iou(hits)
    own = np.asarray(labels) == group
    require(own.any(), "Missing same-class supports")
    generated = sim[:n, :n]
    train = sim[:n, m:]
    native = geometry(raw[:n])
    same = train[:, own].max(axis=1)
    match = nearest_label(train, labels, group)
    bits = np.packbits(raw.reshape(len(raw), -1), axis=1)
    support = {a.tobytes() for a in bits[m:][own]}
    rates = dict(
        template80=float((same >= 0.8).mean()),
        template90=float((same >= 0.9).mean()),
        exact=float(np.mean([a.tobytes() in support for a in bits[:n]])),
        distinct=len({a.tobytes() for a in bits[:n]}),
        label_match=float(match.mean()),
        support_iou=float(same.mean()),
    )

    def compare(skip):
        count = held - skip
        require(2 <= count <= held, "Not enough references")
        test = slice(n + skip, m)
        real = sim[test, test]
        cross = sim[:n, test]
        size = count - 1
        stats = two_way(generated, real, cross)
        self_match = real.copy()
        np.fill_diagonal(self_match, -1)
        return dict(
            **rates,
            **stats,
            **distribution(native, geometry(raw[test])),
            real_count=count,
            balanced_coverage=float(expected_best(cross, size).mean()),
            balanced_fidelity=float(expected_best(cross.T, size).mean()),
            real_loo=float(self_match.max(axis=1).mean()),
            real_match=float(nearest_label(sim[test, m:], labels, group).mean()),
            real_template80=float(np.mean(sim[test, m:][:, own].max(axis=1) >= 0.8)),
        )

    return compare
