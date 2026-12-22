"""Audit paired one-step estimates, spectral errors, and train/validation divergence."""

import argparse
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv, atomic_json
from research.t2i.t2i_loss_panel import Archive, csv_rows
from research.t2i.t2i_phase_replay import BANDS, COLUMNS, SEED
from research.t2i.t2i_phase_stats import panel, SIGMA, STEPS, DENSE, rebound


def evidence(work, d):
    """Never mix the replay and original trajectory, even for an identical defect and step."""
    tasks = read(work / "inputs/tasks.json")
    receipt = {}
    tensors = {}
    for i, task in enumerate(tasks):
        path = work / "data" / str(i)
        stamp = read(path / "full.json")
        f = path / "maps.npz"
        dense = task["kind"] == "dense"
        grid = np.arange(0, 1001, 10 if dense else 100)
        key = ("dense" if dense else "original", task["group"])
        require(
            key not in tensors
            and stamp["task"] == task
            and stamp["sha"] == digest(f)
            and stamp["seed"] == SEED
            and stamp["cols"] == list(COLUMNS)
            and list(map(str, stamp["times"])) == list(SIGMA)
            and stamp["steps"] == grid.tolist(),
            "Wrong series, input, time order or file checksum",
        )
        with np.load(f, allow_pickle=False) as data:
            a = data["metrics"].astype(float)
            base = data["baseline"].astype(float)
        require(
            a.shape == (len(grid), 6, 4, len(COLUMNS))
            and np.isfinite(a).all()
            and np.all(a[..., 0] > 0)
            and np.allclose(a[..., 4] + a[..., 5], a[..., 6] + a[..., 7], atol=2e-5)
            and np.allclose(a[..., 4] + a[..., 5], a[..., 8] + a[..., 9], atol=2e-5),
            "Invalid replay energies",
        )
        tensors[key] = (a, base)
        receipt[str(i)] = dict(
            file=digest(path / "full.json"),
            result=stamp["sha"],
            group=key[1],
            series=key[0],
            device=stamp["device"],
            vae=stamp["vae"],
        )
    require(
        len(tensors) == 32 and len(set(r["vae"]["weights_sha"] for r in receipt.values())) == 1,
        "Missing tasks or mixed VAEs",
    )
    sets = []
    for mode, groups, steps, y, h in (
        ("original", d["groups"], STEPS, d["draw4"].mean(2), 1),
        ("dense", d["dense_groups"], DENSE, d["dense_draws"][:, 19:].mean(2), 3),
    ):
        a, base = map(np.stack, zip(*(tensors[mode, g] for g in groups)))
        sets.append((mode, groups, steps, y, h, a, base))
    return sets, receipt


def divergence(y, train, h, tol):
    """Two endpoints and all intervening readings. Require a matched reversal in the training set."""
    best = int(y.argmin())
    bad = (y >= y[best] * (1 + tol)) & (train <= train[best] * (1 - tol))
    return next((j for j in range(best + 1, len(y) - h) if bad[j : j + h + 1].all()), None)


def gaps(mode, groups, steps, y, h, data, tol):
    for g, primary, b in zip(groups, y, data):
        records = []
        for j, t in enumerate(SIGMA):
            tr = b[:, 3:, j, 0].mean(1)
            val = b[:, :3, j, 0].mean(1)
            best, onset = rebound(primary[:, j], h, tol)
            paired = divergence(val, tr, h, tol)
            held = onset is not None and (tr[onset : onset + h + 1] <= tr[best] * (1 - tol)).all()
            both = held and (val[onset : onset + h + 1] >= val[best] * (1 + tol)).all()
            records.append(
                dict(
                    panel=mode,
                    group=g,
                    t=t,
                    pct=int(round(tol * 100)),
                    h=h * (steps[1] - steps[0]),
                    primary_min=steps[best],
                    primary_onset=steps[onset] if onset is not None else None,
                    training_down=int(held),
                    both=int(both),
                    paired_min=steps[val.argmin()],
                    divergence=steps[paired] if paired is not None else None,
                    confirm=steps[paired + h] if paired is not None else None,
                    end_train_pct=100 * (tr[-1] / tr[val.argmin()] - 1),
                    end_val_pct=100 * (val[-1] / val.min() - 1),
                )
            )
        first = min((r["divergence"] for r in records if r["divergence"] is not None), default=None)
        for r in records:
            r["first"] = int(first is not None and first == r["divergence"])
            r["sole"] = int(r["first"] and sum(v["divergence"] == first for v in records) == 1)
            yield r


def spectrum(mode, steps, y, data, base):
    from scipy.stats import spearmanr

    a = data[:, -len(steps) :, :3].mean(2)
    frozen = data[:, 0, :3].mean(1)
    control = base[:, :3].mean(1)
    for j, t in enumerate(SIGMA):
        for cut in BANDS:
            lo = COLUMNS.index("low" + str(cut))
            hi = lo + 1

            def pair(curve):
                low_part, high_part = curve[..., lo], curve[..., hi]
                return low_part, high_part, low_part / (low_part + high_part)

            low, high, share = pair(a[:, :, j, :])
            b_low, b_high, b_share = pair(frozen[:, j])

            def assoc(v):
                return np.median(
                    [
                        spearmanr(np.diff(np.log(level)), np.diff(np.log(z)))[0]
                        for level, z in zip(y[:, :, j], v)
                    ]
                )

            for s in (200, 500, 1000):
                i = np.flatnonzero(steps == s)[0]
                yield dict(
                    panel=mode,
                    t=t,
                    cut=cut,
                    step=s,
                    share_low=np.median(share[:, i]),
                    base_low=np.median(b_share),
                    low_gain_pct=100 * np.median(1 - low[:, i] / b_low),
                    high_gain_pct=100 * np.median(1 - high[:, i] / b_high),
                    low_wins=int((low[:, i] < b_low).sum()),
                    high_wins=int((high[:, i] < b_high).sum()),
                    low_spearman=assoc(low),
                    high_spearman=assoc(high),
                    iou=np.median(a[:, i, j, 1]),
                    iou50=np.median(a[:, i, j, 3]),
                    boundary=np.median(a[:, i, j, 2]),
                    base_iou=np.median(frozen[:, j, 1]),
                    base_boundary=np.median(frozen[:, j, 2]),
                    vae_iou=np.median(control[:, 0]),
                    vae_boundary=np.median(control[:, 1]),
                )


def past_shape(lar, warning, work):
    """Historical full-sampling masks. Dense rates exist only in the 550-750 interval."""
    tasks = read(work / "inputs/tasks.json")
    weights = {
        (task["kind"] == "dense", task["group"], s): sha
        for task in tasks
        for s, sha in task["weights"].items()
    }
    old = csv_rows(Archive(lar).file("results/outcomes.csv"))
    dense = csv_rows(Archive(warning).file("report/stages.csv"))
    results = {}
    for is_dense, source in ((False, old), (True, dense)):
        for row in source:
            if is_dense and row["mode"] not in ("main", "check"):
                continue
            g, s = row["group"], row["step"]
            require(weights[is_dense, g, s] == row["weight"], "Full sampling used different weights")
            if not is_dense:
                results["original", g, int(s)] = {
                    k: float(row[k]) for k in ("shape", "fresh", "near", "valid_rate")
                }
            else:
                prefix = row["mode"] + "_"
                results.setdefault(("dense", g, int(s)), {}).update(
                    {prefix + k: float(row[k]) for k in ("match", "diversity")}
                )
    require(
        len(results) == 252 + 84 and all(len(v) == 4 for v in results.values()),
        "Incomplete generation reference",
    )
    return results


def run(work, root, lar, warning, out):
    d = panel(root)
    sets, receipt = evidence(work, d)
    refs = past_shape(lar, warning, work)
    rows = []
    events = []
    rates = []
    for mode, groups, steps, y, h, a, control in sets:
        data = a[:, -len(steps) :]
        for n in (1, 3, 5) if mode == "dense" else (1,):
            for tol in (0.01, 0.02, 0.05):
                events.extend(gaps(mode, groups, steps, y, n, data, tol))
        rates.extend(spectrum(mode, steps, y, a, control))
        for g, series in zip(groups, a):
            for step, z in zip(np.arange(0, 1001, steps[1] - steps[0]), series):
                for j, t in enumerate(SIGMA):
                    rows.append(
                        dict(
                            panel=mode,
                            group=g,
                            step=step,
                            t=t,
                            **dict(zip(COLUMNS, z[:3, j].mean(0))),
                            **{"train_" + k: v for k, v in zip(COLUMNS, z[3:, j].mean(0))},
                        )
                    )
    atomic_json(out / "replays.json", receipt)
    write_csv(out / "pixel.csv", rows)
    write_csv(out / "spectra.csv", rates)
    write_csv(out / "gaps.csv", events)
    cols = list(dict.fromkeys(k for row in refs.values() for k in row))
    write_csv(
        out / "sampled.csv",
        [dict(panel=m, group=g, step=s, **{k: r.get(k) for k in cols}) for (m, g, s), r in refs.items()],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "root", "lar", "warning", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
