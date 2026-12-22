"""Post-lock sensitivity to seeds, prior conflict status, and searching many LAR channels."""

import argparse
from pathlib import Path
import numpy as np
from research.t2i.t2i_dense_analysis import trace, layer_grid
from research.t2i.t2i_diversity import WINDOWS, weighted_mean
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_warning import dataset, RULES
from research.t2i.t2i_warning_audit import check_lock, evaluate, covariance
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv, staged_dir


def deletions(match, dist):
    n = len(match)
    return (match.sum() - match) / (n - 1), weighted_mean(dist, np.ones((n, n)) - np.eye(n))


def deletion_panel(pairs, obs):
    data = {}
    for v in load_csv(pairs / "series.csv"):
        if v["mode"] not in WINDOWS or not v["step"].isdecimal():
            continue
        f = pairs / v["file"]
        require(digest(f) == v["sha"], "Changed pairs")
        with np.load(f, allow_pickle=False) as d:
            m, b = deletions(d["match"], d["dist"])
        data[v["group"], v["mode"], int(v["step"])] = m, b, int(v["seed"])
    rows = []
    for g, k, t in sorted(obs):
        r = obs[g, k, t]
        x, y, seeds = zip(*(data[g, k, t + i] for i in (-10, 0, 10)))
        require(len(set(seeds)) == 1, "Changed seed sequence")
        ma, mb = np.diff(x, axis=0)
        da, db = np.diff(y, axis=0)
        conflict = (mb > 1e-12) & (db < -1e-12)
        onset = conflict & ~((ma > 1e-12) & (da < -1e-12))
        strict = conflict & (ma > 1e-12) & (da >= -1e-12)
        row = dict(group=g, mode=k, step=t, target=t + 10, n=len(onset))
        for label, trial in [("onset", onset), ("strict", strict)]:
            flips = np.where(trial != r[label])[0]
            row[label] = r[label]
            row[label + "_changes"] = len(flips)
            row[label + "_seeds"] = " ".join(str(seeds[0] + int(j)) for j in flips)
        rows.append(row)
    return rows


def shift_max(rotations):
    """Use the same shift for every tested projection within a defect."""
    observed = float(np.abs(np.mean([m[0] for m in rotations], axis=0)).max())
    combos = (
        np.array(np.meshgrid(*[np.arange(len(a)) for a in rotations], indexing="ij"))
        .reshape(len(rotations), -1)
        .T
    )
    exceed = 0
    for start in range(0, len(combos), 512):
        codes = combos[start : start + 512]
        peak = np.abs(sum(m[codes[:, i]] for i, m in enumerate(rotations)) / len(rotations)).max(axis=1)
        exceed += int((peak >= observed - 1e-10).sum())
    return observed, len(combos), exceed / len(combos)


def channels(root, obs):
    sets = read(root / "plan.json")["cases"]
    for mode, steps in WINDOWS.items():
        rotations = []
        for i, c in enumerate(sets):
            g = c["group"]
            records = (
                read(root / "heldout" / f"{i}.json")["diagnostics"]
                if mode == "branch"
                else trace(root, g)
            )
            by_step = {r["step"]: r for r in records}
            mat = np.stack([layer_grid(by_step[s]["layers"]).mean(2).ravel() for s in steps])
            x = np.hstack([np.diff(mat, axis=0)[1:-1], np.diff(mat, n=2, axis=0)[:-1]])
            y = np.array([obs[g, mode, s]["onset"] for s in steps[2:-1]])
            require(len(x) == len(y) and 0 < y.sum() < len(y), "Undefined layer statistic")
            rotations.append(np.stack([covariance(x, np.roll(y, j)) for j in range(len(y))]))
        require(np.isfinite(rotations).all(), "Undefined correlation")
        avg = np.mean([r[0] for r in rotations], axis=0)
        j = int(np.abs(avg).argmax())
        observed, n, p = shift_max(rotations)
        yield dict(
            mode=mode,
            signal="speed" if j < 128 else "acceleration",
            block=j % 128 // 4,
            projection="QKVO"[j % 4],
            signed_r=avg[j],
            max_abs_r=observed,
            rotations=n,
            shift_ge=p,
        )


def eligible(row, target):
    if target == "onset":
        return bool(row["at_risk"])
    require(target == "strict", "Unknown eligibility rule")
    _, match, _, diversity = row["features"]["masks"]
    return match > 0 and diversity >= 0


def risk_set(obs, lock):
    """Separate antecedent check. No refitting and no data beyond the issue step."""
    preds = load_csv(lock / "predictions.csv")
    for mode in WINDOWS:
        for method in RULES:
            for label in ("onset", "strict"):
                selected = []
                for p in preds:
                    if (p["mode"], p["rule"]) != (mode, method):
                        continue
                    event = obs[p["group"], mode, int(p["step"])]
                    if eligible(event, label):
                        selected.append(
                            {label: event[label], "score": float(p["score"]), "alert": int(p["alert"])}
                        )
                yield dict(mode=mode, rule=method, target=label, **evaluate(selected, label))


def run(a):
    check_lock(a.pairs, a.lock)
    obs = {(v["group"], v["mode"], v["step"]): v for v in dataset(read(a.lock / "inputs.json"))}
    with staged_dir(a.out) as out:
        write_csv(out / "deletions.csv", deletion_panel(a.pairs, obs))
        write_csv(out / "scan.csv", list(channels(a.root, obs)))
        write_csv(out / "risk_set.csv", list(risk_set(obs, a.lock)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pairs", "lock", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
