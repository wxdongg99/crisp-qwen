"""Read-only replication of an independent sample-count experiment. Not imported by selectors."""

import argparse
from itertools import product
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import read, require, write_csv, staged_dir, atomic_json
from crisp_qwen.core.hashing import digest

PAIRS = ((3, 23), (12, 23))
CONFIRM = ((6, 23), (3, 47), (12, 47))


def nearest(steps, target):
    return min(steps, key=lambda s: (abs(s - target), s))


def excess(loss, best):
    return 100 * (loss / best - 1)


def resample(values):
    x = np.asarray(values, float)
    idx = np.random.default_rng(0).integers(0, len(x), (20000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return dict(mean=x.mean(), lo=lo, hi=hi)


def signs(deltas):
    x = np.asarray(deltas, float)
    require(0 < len(x) <= 12, "Expected a small product-level paired sample")
    null = np.asarray(list(product((1.0, -1.0), repeat=len(x)))) @ x
    return float(np.mean(null >= x.sum() - 1e-12))


def check_data(root, plan):
    total = 0
    for p, g in plan.items():
        files = g["train"] + g["val"]
        masks = np.load(root / f"data/{p}.npy", allow_pickle=False)
        require(
            len(g["train"]) == 12
            and len(g["val"]) >= 6
            and masks.shape == (len(files), 256, 256)
            and len(set(files)) == len(files) == len({(m > 0).tobytes() for m in masks})
            and all(m.any() and not m.all() for m in masks),
            "Invalid or intersecting masks",
        )
        total += len(files)
    return total


def record(root, p, n, seed, nv):
    folder = root / f"main/{p}-n{n}-s{seed}"
    row = read(folder / "done.json")
    job = row["job"]
    seq = row["rows"]
    require(
        job["ids"] == list(range(n))
        and job["seed"] == seed
        and job["product"] == p
        and [q["step"] for q in seq] == list(range(0, seq[-1]["step"] + 1, 50)),
        "Wrong job or cadence",
    )
    raw, ema = {}, {}
    with np.load(folder / "arrays.npz", allow_pickle=False) as z:
        require(
            len(z["log"]) == seq[-1]["step"]
            and np.array_equal(z["log"][:, 0], np.arange(1, len(z["log"]) + 1)),
            "Unfinished optimizer",
        )
        for q in seq:
            s = q["step"]
            for target, label in ((raw, "val"), (ema, "ema")):
                if label == "ema" and (s == 0 or s % 100):
                    continue
                v = z[f"{label}_{s}"]
                require(
                    v.shape == (3, nv, 4)
                    and np.isfinite(v).all()
                    and np.min(v) > 0
                    and abs(v.mean() - q[label]) < 1e-10,
                    "Metric mismatch",
                )
                if s >= 100:
                    target[s] = float(v.mean())
    return (
        raw,
        ema,
        job["steps"],
        row["device"],
        digest(folder / "arrays.npz"),
        digest(folder / "done.json"),
    )


def summarize(p, n, seed, raw, ema):
    best = min(raw, key=raw.get)
    floor = raw[best]
    joint = min(floor, min(ema.values()))
    short = {k: v for k, v in raw.items() if k <= 700}
    require(all(k in raw for k in (100, 250, 500, 700)) and 100 * n in ema, "Missing anchor")
    raw80 = nearest(raw, 80 * n)
    coarse = nearest(ema, 80 * n)
    picked = 100 * n
    return dict(
        product=p,
        n=n,
        seed=seed,
        phase=1 if (n, seed) in PAIRS else 2,
        end=max(raw),
        best=best,
        common_best=min(short, key=short.get),
        raw_min=floor,
        ema_best=min(ema, key=ema.get),
        ema_min=min(ema.values()),
        raw80_step=raw80,
        ema100_joint=excess(ema[picked], joint),
        raw80_joint=excess(raw[coarse], joint),
        ema80_joint=excess(ema[coarse], joint),
        ema_lag_joint=excess(ema[nearest(ema, 80 * n + 100)], joint),
        raw80_coarse_step=coarse,
        ema100_step=picked,
        raw80=excess(raw[raw80], floor),
        raw80_coarse=excess(raw[coarse], floor),
        raw100=excess(raw[picked], floor),
        fixed500=excess(raw[500], floor),
        fixed250=excess(raw[250], floor),
        ema500=excess(ema[500], floor),
        ema400=excess(ema[400], floor),
        ema_lag=excess(ema[nearest(ema, 80 * n + 100)], floor),
        ema_lag_self=excess(ema[nearest(ema, 80 * n + 100)], min(ema.values())),
        ema_lag_step=nearest(ema, 80 * n + 100),
        ema80=excess(ema[coarse], floor),
        ema100=excess(ema[picked], floor),
        ema100_self=excess(ema[picked], min(ema.values())),
        ema80_self=excess(ema[coarse], min(ema.values())),
        ema100_same_step=excess(ema[picked], raw[picked]),
        ema_floor_change=excess(min(ema.values()), floor),
        raw80_same_grid=excess(raw[coarse], min(raw[s] for s in ema)),
        ema_floor_same_grid=excess(min(ema.values()), min(raw[s] for s in ema)),
        raw_at_lag=excess(raw[nearest(raw, picked - 99 * (1 - 0.99**picked))], floor),
        raw80_capped700=excess(short[nearest(short, 80 * n)], min(short.values())),
        fixed500_capped700=excess(short[500], min(short.values())),
    )


def fold_results(root, p, full):
    curves = []
    for k in range(3):
        d = root / f"fold/{p}-f{k}-s23"
        if not (d / "done.json").is_file():
            return
        meta = read(d / "done.json")
        j = meta["job"]
        require(
            j["hold"] == [2 * k, 2 * k + 1]
            and sorted(j["hold"] + j["ids"]) == list(range(6))
            and not j["early"],
            "Bad held fold",
        )
        with np.load(d / "arrays.npz", allow_pickle=False) as archive:
            steps = range(100, 801, 50)
            x = np.array([archive[f"hold_{t}"].mean() for t in steps])
            require(len(archive["log"]) == 800 and (x > 0).all(), "Incomplete fold")
            curves.append(x / x.mean())
    chosen = steps[int(np.mean(curves, axis=0).argmin())]
    picked = nearest(full, 1.5 * chosen)
    return dict(
        product=p,
        fold=chosen,
        pick=picked,
        censored=int(1.5 * chosen > max(full)),
        fixed300=excess(full[300], min(full.values())),
        fixed350=excess(full[350], min(full.values())),
        transferred=excess(full[picked], min(full.values())),
        uniform=excess(full[nearest(full, 480)], min(full.values())),
        without_scale=excess(full[nearest(full, chosen)], min(full.values())),
    )


def summaries(rows):
    for phase in {r["phase"] for r in rows}:
        a = [r for r in rows if r["phase"] == phase]
        for n in [0, *sorted({r["n"] for r in a})]:
            b = [r for r in a if not n or r["n"] == n]
            for k in (
                "raw80",
                "raw80_coarse",
                "raw100",
                "fixed500",
                "fixed250",
                "ema80",
                "ema100",
                "ema500",
                "ema400",
                "ema_lag",
                "ema_lag_self",
                "ema100_self",
                "ema100_joint",
                "ema80_joint",
                "raw80_joint",
                "ema_lag_joint",
                "ema80_self",
                "ema_floor_change",
                "raw80_same_grid",
                "ema_floor_same_grid",
                "raw_at_lag",
                "raw80_capped700",
                "fixed500_capped700",
            ):
                v = np.array([r[k] for r in b])
                yield dict(
                    phase=phase,
                    n=n,
                    rule=k,
                    count=len(v),
                    mean_pct=v.mean(),
                    median=np.median(v),
                    negative=int((v < 0).sum()),
                    within5=int((v <= 5).sum()),
                    absolute_within5=int((abs(v) <= 5).sum()),
                )


def contrasts(rows):
    names = sorted({r["product"] for r in rows})
    cols = {(r["product"], r["n"], r["seed"]): r for r in rows}
    for seed in (23, 47):
        if not all((p, n, seed) in cols for p in names for n in (3, 12)):
            continue
        for key in ("best", "common_best"):
            diff = np.array(
                [np.log(cols[p, 12, seed][key] / cols[p, 3, seed][key]) / np.log(4) for p in names]
            )
            yield dict(
                scope=f"s{seed}",
                contrast="slope_" + key,
                products=len(diff),
                **resample(diff),
                p_positive=signs(diff),
                positive=int((diff > 0).sum()),
            )
    for name, inds in (("discovery", PAIRS), ("confirmation", CONFIRM), ("repeat", ((3, 47), (12, 47)))):
        if not all((p, n, s) in cols for p in names for n, s in inds):
            continue
        for a, b in (
            ("raw80", "fixed500"),
            ("raw80", "fixed250"),
            ("raw80_capped700", "fixed500_capped700"),
            ("ema100", "raw80_coarse"),
            ("ema100", "raw80"),
            ("ema100", "raw100"),
            ("ema80", "raw80_coarse"),
            ("ema100_self", "raw80_same_grid"),
            ("ema100", "ema80"),
            ("ema100", "ema400"),
            ("ema100", "ema_lag"),
            ("ema100_self", "ema_lag_self"),
        ):
            diffs = np.array(
                [np.mean([cols[p, n, s][a] - cols[p, n, s][b] for n, s in inds]) for p in names]
            )
            yield dict(
                scope=name,
                contrast=a + "-" + b,
                products=len(diffs),
                **resample(diffs),
                p_positive=None,
                positive=int((diffs > 0).sum()),
            )


def threshold_recheck(root, plan):
    """Rebuild the threshold pool inside each training fold as a sensitivity check."""
    keys = [(p, n) for p in plan for n in (3, 12)]
    values, features = {}, {}
    refpath = root / "reflar/s23/arrays.npz"
    with np.load(refpath, allow_pickle=False) as ref:
        require(all(f"w2_{t}" in ref for t in range(100, 1501, 100)), "Partial reference LAR")
        for p, n in keys:
            name = f"{p}-n{n}-s23"
            path = root / "main" / name
            steps = [r["step"] for r in read(path / "done.json")["rows"] if r["step"] >= 100]
            with np.load(path / "arrays.npz", allow_pickle=False) as z:
                loss = {s: float(z[f"val_{s}"].mean()) for s in steps}
                values[p, n] = {s: excess(v, min(loss.values())) for s, v in loss.items()}
                features[p, n] = {}
                for s in steps:
                    x, y, w = (z[f"{k}_{s}"] for k in ("x2", "y2", "w2"))
                    f = 1 + np.log(y / (x * w[:, None])) / (2 * np.log(4096))
                    v = f[2::4, 1]
                    row = dict(
                        all_v=v.mean(),
                        middle_v=v[10:22].mean(),
                        probe=z[f"probe_{s}"].mean() / z["probe_50"].mean(),
                    )
                    if s % 100 == 0:
                        a, b = [ref[f"{k}_{p}_{s}"][:n].sum(0) for k in ("x2", "y2")]
                        prior = 1 + np.log(b / (a * ref[f"w2_{s}"][:, None])) / (2 * np.log(4096))
                        row.update(
                            all_delta=(prior - f)[2::4, 1].mean(),
                            middle_delta=(prior - f)[42:90:4, 1].mean(),
                        )
                    features[p, n][s] = row
    for grid in (50, 100):
        names = (
            ("all_v", "middle_v", "probe")
            if grid == 50
            else ("all_v", "middle_v", "all_delta", "middle_delta")
        )
        for key in names:
            paths = {k: [s for s in v if s % grid == 0] for k, v in features.items()}
            inputs = {k: np.array([features[k][s][key] for s in steps]) for k, steps in paths.items()}
            errors = {k: np.array([values[k][s] for s in steps]) for k, steps in paths.items()}
            for strict in (False, True):
                for p in plan:
                    train = [k for k in keys if k[0] != p]
                    pool = train if strict else keys
                    bins = np.quantile(
                        np.concatenate([inputs[k] for k in pool]), np.linspace(0.03, 0.97, 32)
                    )
                    thresholds = np.repeat(bins, 2)
                    slopes = np.tile([1, -1], len(bins))
                    index = {}
                    for k in keys:
                        hits = slopes[:, None] * (inputs[k][None, :] - thresholds[:, None]) >= 0
                        index[k] = np.where(hits.any(1), hits.argmax(1), len(inputs[k]) - 1)
                    picked = int(np.mean([errors[k][index[k]] for k in train], 0).argmin())
                    for n in (3, 12):
                        g = (p, n)
                        j = index[g][picked]
                        yield dict(
                            product=p,
                            n=n,
                            grid=grid,
                            method=key,
                            strict=int(strict),
                            selected=paths[g][j],
                            excess=errors[g][j],
                            threshold=thresholds[picked],
                            direction=slopes[picked],
                        )


def audit(root, out):
    plan = read(root / "data/plan.json")
    masks = check_data(root, plan)
    rows, folds = [], []
    for p, spec in plan.items():
        nv = len(spec["val"])
        for n, s in (*PAIRS, *CONFIRM):
            if not (root / f"main/{p}-n{n}-s{s}/done.json").is_file():
                continue
            raw, ema, limit, device, sha, meta = record(root, p, n, s, nv)
            rows.append(
                dict(
                    summarize(p, n, s, raw, ema),
                    nv=nv,
                    limit=limit,
                    device=device,
                    archive=sha,
                    meta=meta,
                )
            )
            if n == 6 and (fold := fold_results(root, p, raw)):
                folds.append(fold)
    require(len(plan) == 9 and sum(r["phase"] == 1 for r in rows) == 18, "Incomplete discovery set")
    with staged_dir(out) as d:
        for filename, values in (
            ("products", rows),
            ("thresholds", list(threshold_recheck(root, plan))),
            ("summary", list(summaries(rows))),
            ("effects", list(contrasts(rows))),
            ("folds", folds),
        ):
            if values:
                write_csv(d / (filename + ".csv"), values)
        atomic_json(
            d / "audit.json",
            dict(
                products=len(plan),
                masks=masks,
                plan=digest(root / "data/plan.json"),
                main=len(rows),
                fold_products=len(folds),
                files={p.name: digest(p) for p in sorted(d.iterdir())},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    audit(**vars(p.parse_args()))
