"""Retrospective event windows, validation-image sensitivity and step uncertainty."""

import argparse
from itertools import product
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import write_csv, require
from research.t2i.t2i_loss_panel import SIGMA
from research.t2i.t2i_loss_position import load, locked, STEPS


def slopes(x, width):
    """OLS fitted change over one side of a symmetric window, centered on each eligible checkpoint."""
    require(width >= 1 and len(x) >= 2 * width + 1, "Insufficient history")
    windows = np.lib.stride_tricks.sliding_window_view(x, width + 1, axis=0)
    t = np.arange(width + 1) - width / 2
    total = np.tensordot(windows, t * width / (t @ t), axes=([-1], [0]))
    return total[:-width], total[width:]


def bootstrap(draws, steps, minimum):
    """Resample images as units. All sigmas and timepoints travel with the same source image."""
    require(draws.shape == (len(steps), 3, 4) and np.isfinite(draws).all(), "Invalid image panel")
    by_image = draws.mean(2)
    res = np.array(list(product(range(3), repeat=3)))
    indices = by_image[:, res].mean(-1).argmin(0)
    times = steps[indices]
    omitted = [by_image[:, [k for k in range(3) if k != j]].mean(1).argmin() for j in range(3)]
    return (
        dict(
            exact=int((times == minimum).sum()),
            within100=int((abs(times - minimum) <= 100).sum()),
            low=int(times.min()),
            high=int(times.max()),
            lomo=" ".join(map(str, steps[omitted])),
        ),
        indices,
        omitted,
    )


def inspect(tag, groups, x, y, draws, steps):
    uncertainty = []
    noise = []
    loo = []
    score = []
    for key, values, array in zip(groups, y, draws):
        optimum = values.argmin()
        matrix = array.mean(1)
        replay = matrix.mean(1)
        require(replay.argmin() == optimum, "Minimum moved in local replay")
        info, indices, others = bootstrap(array, steps, steps[optimum])
        close = values <= 1.01 * values.min()
        eligible = steps[close]
        uncertainty.append(
            dict(
                panel=tag,
                group=key,
                step=steps[optimum],
                loss=values.min(),
                near=len(eligible),
                first1=eligible[0],
                last1=eligible[-1],
                runner_up_pct=100 * (np.partition(values, 1)[1] / values.min() - 1),
                **info,
            )
        )
        for i, (step, err, raw, mse) in enumerate(zip(steps, values, matrix, replay)):
            score.append(
                dict(
                    panel=tag,
                    group=key,
                    step=step,
                    loss=err,
                    replayed=mse,
                    near=int(close[i]),
                    votes=int((indices == i).sum()),
                    **{"loss_" + k: v for k, v in zip(SIGMA, raw)},
                )
            )
        for j, ix in enumerate(others):
            a = array[:, j].mean(1)
            loo.append(
                dict(
                    panel=tag,
                    group=key,
                    left_out=j,
                    chosen=steps[ix],
                    best=steps[a.argmin()],
                    heldout=a[ix],
                    fixed=a[steps == 500][0],
                    gain_pct=100 * (1 - a[ix] / a[steps == 500][0]),
                    regret_pct=100 * (a[ix] / a.min() - 1),
                )
            )
        for sigma, u in zip(SIGMA, matrix.T):
            noise.append(
                dict(
                    panel=tag,
                    group=key,
                    sigma=sigma,
                    best=steps[u.argmin()],
                    distance=steps[u.argmin()] - steps[optimum],
                    value=u[optimum],
                    ratio=u[optimum] / matrix[optimum].sum(),
                )
            )
    return uncertainty, score, noise, loo


def window_summary(groups, x, loss, names, steps, width):
    """The first and last bins have no two-sided evidence. Controls use all other eligible centers."""
    before, after, background, peaks, dips, slowing = [], [], [], [], [], []
    per_group = []
    for g, curve, y in zip(groups, x, loss):
        i = int(y.argmin())
        if i < width or i >= len(y) - width:
            continue
        left, right = slopes(curve, width)
        pivot = i - width
        a, b = left[pivot], right[pivot]
        other = np.arange(len(left)) != pivot
        before.append(a)
        after.append(b)
        peaks.append(((left[other] > 0) & (right[other] < 0)).mean(0))
        dips.append(((left[other] < 0) & (right[other] > 0)).mean(0))
        slowing.append((abs(right[other]) < abs(left[other])).mean(0))
        background.append(np.mean(np.abs(left[other]), 0))
        per_group.extend(
            dict(
                group=g,
                step=steps[i],
                name=k,
                left=u,
                center=v,
                right=w,
                slope_before=left_delta,
                slope_after=r,
                curvature=r - left_delta,
            )
            for k, u, v, w, left_delta, r in zip(
                names, curve[i - width], curve[i], curve[i + width], a, b
            )
        )
    left_values, r = np.array(before), np.array(after)
    result = []
    for j, key in enumerate(names):
        a, b = left_values[:, j], r[:, j]
        result.append(
            dict(
                name=key,
                n=len(left_values),
                before=np.median(a),
                after=np.median(b),
                acc=np.median(b - a),
                positive_before=int((a > 0).sum()),
                positive_after=int((b > 0).sum()),
                peak=int(((a > 0) & (b < 0)).sum()),
                peak_control=np.mean(peaks, axis=0)[j],
                trough=int(((a < 0) & (b > 0)).sum()),
                trough_control=np.mean(dips, axis=0)[j],
                slowing=int((abs(b) < abs(a)).sum()),
                slowing_control=np.mean(slowing, axis=0)[j],
                abs_before=np.mean(abs(a)),
                abs_control=np.mean(background, axis=0)[j],
            )
        )
    return result, per_group


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "lock", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    d = load(args.panel)
    locked(args.panel, args.lock)
    tables = [[], [], [], []]
    windows = []
    details = []
    for tag, groups, x, y, raw, steps in [
        ("original", d["groups"], d["features"][:, 1:], d["loss"], d["draws"], STEPS),
        (
            "replay",
            d["dense_groups"],
            d["dense_features"][:, 19:],
            d["dense_draws"][:, 19:].mean((2, 3)),
            d["dense_draws"][:, 19:],
            np.arange(200, 1001, 10),
        ),
    ]:
        for obj, rows in zip(tables, inspect(tag, groups, x, y, raw, steps)):
            obj.extend(rows)
        combined = np.concatenate([x, y[:, :, None], raw.mean(2)], axis=-1)
        names = list(d["names"]) + ["loss"] + ["loss_" + s for s in SIGMA]
        for w in [1] if tag == "original" else [3, 5]:
            summary, examples = window_summary(groups, combined, y, names, steps, w)
            for table, tmp in ((windows, summary), (details, examples)):
                table.extend(dict(panel=tag, radius=w * (steps[1] - steps[0]), **a) for a in tmp)
    for key, rows in zip(
        ["stability", "reference", "noise", "source-check", "events", "windows"],
        tables + [windows, details],
    ):
        write_csv(args.out / (key + ".csv"), rows)


if __name__ == "__main__":
    main()
