"""Follow-up controls after observing frequent high-noise troughs at total-loss minima."""

from pathlib import Path
import argparse
import numpy as np

from crisp_qwen.core.io import require, write_csv
from research.t2i.t2i_loss_panel import SIGMA
from research.t2i.t2i_loss_signals import test_panel, TESTS
from research.t2i.t2i_loss_events import slopes
from research.t2i.t2i_loss_position import load, locked, STEPS


def troughs(loss, target, width):
    before, after = slopes(loss, width)
    ix = target.argmin() - width
    if ix < 0 or ix >= len(before):
        return None
    turns = (before < 0) & (after > 0)
    return bool(turns[ix]), float(np.delete(turns, ix).mean())


def controls(groups, loss, values, steps, width):
    by = []
    require(np.array_equal(values.mean((2, 3)).argmin(1), loss.argmin(1)), "Replayed minima moved")
    for group, total, obs in zip(groups, loss, values):
        for j, s in enumerate(SIGMA):
            part = obs[:, :, j].mean(1)
            other = np.delete(obs, j, axis=2).mean((1, 2))
            for label, ref in (("total", total), ("other_three", other)):
                result = troughs(part, ref, width)
                k = int(part.argmin())
                by.append(
                    dict(
                        group=group,
                        sigma=s,
                        target=label,
                        target_step=steps[ref.argmin()],
                        noise_step=steps[k],
                        gap=abs(int(steps[ref.argmin()] - steps[k])),
                        excess_pct=100 * (ref[k] / ref.min() - 1),
                        eligible=int(result is not None),
                        turn=int(result[0]) if result else None,
                        background=result[1] if result else None,
                    )
                )
    return by


def paired_folds(groups, draws, steps):
    out = []
    for g, m in zip(groups, draws):
        require(m.shape == (len(steps), 3, 4), "Incomplete image trajectories")
        for j in range(3):
            train = np.delete(m, j, axis=1).mean(axis=1)
            test = m[:, j].mean(1)
            for rule, curve in [("all", train.mean(1)), *zip(SIGMA, train.T)]:
                idx = curve.argmin()
                ref = test[steps == 500][0]
                out.append(
                    dict(
                        group=g,
                        held_image=j,
                        rule=rule,
                        selected=steps[idx],
                        test=test[idx],
                        relative_to_500=100 * (test[idx] / ref - 1),
                    )
                )
    return out


def run(panel, lock, out):
    d = load(panel)
    locked(panel, lock)
    results = []
    modes = []
    for tag, groups, loss, values, steps in [
        ("original", d["groups"], d["loss"], d["draws"], STEPS),
        (
            "replay",
            d["dense_groups"],
            d["dense_draws"][:, 19:].mean((2, 3)),
            d["dense_draws"][:, 19:],
            np.arange(200, 1001, 10),
        ),
    ]:
        for w in [1] if tag == "original" else [3, 5]:
            results.extend(
                dict(panel=tag, radius=w * (steps[1] - steps[0]), **row)
                for row in controls(groups, loss, values, steps, w)
            )
        modes.extend(dict(panel=tag, **row) for row in paired_folds(groups, values, steps))
    write_csv(out / "noise-control.csv", results)
    write_csv(out / "source-noise.csv", modes)
    curves = []
    products = np.array([g.split("/")[0] for g in d["groups"]])
    for i, s in enumerate(SIGMA):
        match = np.array([name.endswith("_" + s) for name in d["names"]])
        cor, agree, p, _ = test_panel(
            d["features"][:, 1:, match], d["draws"][:, :, :, i].mean(2), products
        )
        for j, name in enumerate(d["names"][match]):
            for k, op in enumerate(TESTS):
                curves.append(
                    dict(
                        sigma=s,
                        name=name,
                        test=op,
                        r=cor[k, j],
                        signs=agree[k, j],
                        p=min(1.0, p[k, j] * len(SIGMA)),
                    )
                )
    write_csv(out / "matched-noise.csv", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("panel", "lock", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.panel, a.lock, a.out)
