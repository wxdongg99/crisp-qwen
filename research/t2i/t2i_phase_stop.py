"""Replay contour/detail stopping candidates against unseen Gaussian draws and full sampling."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.io import write_csv, require
from research.t2i.t2i_phase_geometry import evidence, past_shape
from research.t2i.t2i_phase_stats import panel, STEPS, SIGMA
from research.t2i.t2i_phase_replay import COLUMNS


def decision(loss, hits, stride=1, reps=1):
    """A trigger at step s costs all updates through s. Restore the best MSE seen by then."""
    for i in range((reps - 1) * stride, len(loss)):
        if all(hits[i - j * stride] for j in range(reps)):
            return int(loss[: i + 1].argmin()), i, 1
    return int(loss.argmin()), len(loss) - 1, 0


def detail_window(held, train, h, tol, cut=16):
    k = COLUMNS.index("low" + str(cut))
    # Absolute spectral SSE per foreground pixel, equal weight for all four times.
    a = held[:, :, k : k + 2].mean(1)
    b = train[:, :, k + 1].mean(1)
    stuck = (a[h:] >= a[:-h] * (1 - tol)).all(1)
    fitting = b[h:] < b[:-h] * (1 - tol)
    return np.r_[np.zeros(h, bool), stuck & fitting]


def choices(steps, scores, held, train, h):
    """scores contains only the first validation draw, with the image split already applied."""
    loss = scores.mean(1)
    mid = np.flatnonzero(steps == 500)[0]
    last = len(steps) - 1
    yield "fixed500", (mid, mid, 0)
    yield "mse", (int(loss.argmin()), last, 0)
    yield "relative", (int((scores / scores[:1]).mean(1).argmin()), last, 0)
    yield "mse625", (int(scores[:, SIGMA.index("625")].argmin()), last, 0)
    yield "patience", decision(loss, loss >= np.minimum.accumulate(loss) * 1.02, h, 2)
    for pct in (1, 2, 5):
        flag = detail_window(held, train, h, pct / 100)
        yield f"detail{pct}", decision(loss, flag)
        if pct == 2:
            yield "twice", decision(loss, flag, h, 2)


def compare(d, sets, refs, root):
    from research.t2i.t2i_loss_recheck import replay

    all_draws, _ = replay(root / "panel", root / "repeat", d["groups"])
    for mode, groups, steps, _, _, a, control in sets:
        for i, g in enumerate(groups):
            data = a[i, -len(steps) :]
            train = data[:, 3:].mean(1)
            if mode == "original":
                draws = all_draws[i]
                ref = draws[:, 0]
            else:
                ref = d["dense_draws"][i, 19:]
            for h in [1] if mode == "original" else [3, 5]:
                for leave in [-1, 0, 1, 2] if mode == "original" else [-1]:
                    use = [k for k in range(3) if k != leave]
                    choice = ref[:, use].mean(1)
                    held = data[:, use].mean(1)
                    if mode == "original":
                        test = draws[:, 1:][:, :, [leave] if leave >= 0 else use].mean((1, 2, 3))
                    else:
                        # No independent second dense set for primary MSE. Mark explicitly as in-panel.
                        test = choice.mean(1)
                    for name, (k, n, flag) in choices(steps, choice, held, train, h):
                        r = refs.get((mode, g, steps[k]), {}) if leave < 0 else {}
                        yield dict(
                            panel=mode,
                            group=g,
                            rule=name,
                            h=h * (steps[1] - steps[0]),
                            leave=leave,
                            trigger=flag,
                            selected=steps[k],
                            cost=steps[n],
                            test_best=steps[test.argmin()],
                            excess=100 * (test[k] / test.min() - 1),
                            shape=r.get("shape"),
                            fresh=r.get("fresh"),
                        )


def aggregate(rows):
    for mode, h, split in (
        ("original", 100, "noise"),
        ("original", 100, "image"),
        ("dense", 30, "same"),
        ("dense", 50, "same"),
    ):
        subset = [
            a
            for a in rows
            if a["panel"] == mode and a["h"] == h and (a["leave"] >= 0) == (split == "image")
        ]
        for name in sorted(set(a["rule"] for a in subset)):
            v = [a for a in subset if a["rule"] == name]

            def mean(k):
                return np.mean([a[k] for a in v]) if v[0][k] is not None else None

            yield dict(
                panel=mode,
                h=h,
                split=split,
                rule=name,
                cases=len(v),
                triggers=sum(a["trigger"] for a in v),
                selected=mean("selected"),
                cost=mean("cost"),
                excess=mean("excess"),
                shape=mean("shape"),
                fresh=mean("fresh"),
            )


def generate_checks(d, sets, refs):
    """Pair full-denoising results at the very same weights. No ranking by the sampled scores."""
    from scipy.stats import spearmanr
    from research.t2i.t2i_loss_signals import kernel

    mode, groups, steps, y, h, a, _ = sets[0]
    require(np.array_equal(steps, STEPS), "Bad comparison grid")
    val = a[:, -len(STEPS) :, :3].mean(2)
    group = d["products"]
    features = {"all": y.mean(2)}
    for j, t in enumerate(SIGMA):
        features[t] = y[:, :, j]
        for k in ("low16", "high16", "iou", "boundary"):
            features[k + "_" + t] = val[:, :, j, COLUMNS.index(k)]
    for target in ("shape", "fresh"):
        measured = np.array([[refs[mode, g, s][target] for s in steps] for g in groups])
        for key, feat in features.items():
            # Orient each feature toward better quality, so positive means agreement.
            q = feat if key.startswith(("iou", "boundary")) else -feat
            for op in ("level", "speed"):
                x, b = (q, measured) if op == "level" else (np.diff(q), np.diff(measured))
                cor = []
                for cat in np.unique(group):
                    use = group == cat
                    cor.append(float(np.trace(kernel(x[use, :, None], b[use])[:, :, 0])))
                per = [spearmanr(u, v)[0] for u, v in zip(x, b) if np.ptp(u) > 0 and np.ptp(v) > 0]
                yield dict(
                    metric=target,
                    quality=key,
                    op=op,
                    age_adjusted=np.mean(cor),
                    positive=sum(z > 0 for z in cor),
                    unadjusted_median=np.median(per),
                    nonconstant=len(per),
                )


def run(work, root, lar, warning, out):
    d = panel(root)
    sets, _ = evidence(work, d)
    refs = past_shape(lar, warning, work)
    rows = list(compare(d, sets, refs, root))
    write_csv(out / "choices.csv", rows)
    write_csv(out / "selection.csv", list(aggregate(rows)))
    write_csv(out / "sampling-check.csv", list(generate_checks(d, sets, refs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "lar", "warning", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
