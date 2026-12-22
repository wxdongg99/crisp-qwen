"""Leave one whole defect out. Only the other defects' main histories may set an alert rule."""

import argparse
from pathlib import Path

import numpy as np

from research.t2i.t2i_dense_analysis import trace, layer_grid
from research.t2i.t2i_diversity import WINDOWS
from research.t2i.t2i_lar import load_csv
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest

RULES = ("lar", "masks", "combined", "time")
BANDS = ("early", "mid", "late")
COLUMNS = ("group", "mode", "step", "match", "diversity", "lar")


def conflict(a, b):
    return b["match"] > a["match"] and b["diversity"] < a["diversity"]


def inputs(seq):
    """Receive exactly the three checkpoints up to t. No held-out loss or future mask."""
    a, b, c = seq
    z = np.array([r["lar"] for r in seq], dtype=float)
    require(z.shape == (3, 6) and np.isfinite(z).all(), "Invalid band features")
    v = np.diff(z, axis=0)
    lar = [*v[1], *(v[1] - v[0])]
    masks = [r[k] - p[k] for k in ("match", "diversity") for p, r in ((a, b), (b, c))]
    return dict(lar=lar, masks=masks, combined=lar + masks, time=[c["step"]])


def examples(rows):
    require(len(rows) >= 4 and len({(r["group"], r["mode"]) for r in rows}) == 1, "Mixed sequence")
    require(
        all(set(r) == set(COLUMNS) and 0 <= r["match"] <= 1 and 0 <= r["diversity"] <= 1 for r in rows),
        "Unexpected training inputs",
    )
    require(all(b["step"] == a["step"] + 10 for a, b in zip(rows, rows[1:])), "Missing time point")
    out = []
    for i in range(2, len(rows) - 1):
        prev, now, later = rows[i - 1 : i + 2]
        features = inputs(rows[i - 2 : i + 1])
        joint = conflict(now, later)
        onset = joint and not conflict(prev, now)
        far = not joint and conflict(later, rows[i + 2]) if i + 2 < len(rows) else None
        dm = later["match"] - now["match"]
        dd = later["diversity"] - now["diversity"]
        out.append(
            dict(
                group=now["group"],
                mode=now["mode"],
                step=now["step"],
                target=later["step"],
                onset=int(onset),
                joint=int(joint),
                strict=int(
                    onset and now["match"] > prev["match"] and now["diversity"] >= prev["diversity"]
                ),
                material=int(onset and dm >= 0.05 and dd <= -0.02),
                far=int(far) if far is not None else None,
                at_risk=int(not conflict(prev, now)),
                dm=dm,
                dd=dd,
                features=features,
            )
        )
    return out


def read_signals(root, pairs):
    """Bind every measurement to its actual weight. Keep other endpoint controls out of the trace."""
    plan = read(root / "plan.json")
    meta = read(pairs / "receipt.json")
    require(
        meta["plan"] == digest(root / "plan.json") and meta["series"] == digest(pairs / "series.csv"),
        "Source identity changed",
    )
    series = load_csv(pairs / "series.csv")
    panel = {(r["group"], r["mode"], r["step"]): r for r in series}
    require(len(panel) == len(series) == meta["stages"], "Duplicate or missing measurement")
    bands = plan["block_bands"]
    require(bands == [[0, 9], [10, 21], [22, 31]], "Band boundaries changed")
    rows = []
    for idx, case in enumerate(plan["cases"]):
        group = case["group"]
        replay = {r["step"]: r for r in trace(root, group)}
        branch = {r["step"]: r for r in read(root / "heldout" / f"{idx}.json")["diagnostics"]}
        for mode, steps in WINDOWS.items():
            for s in steps:
                source = panel[group, mode, str(s)]
                record = (branch if mode == "branch" else replay)[s]
                require(record["weight"] == source["weight"], "Wrong checkpoint for mask")
                grid = layer_grid(record["layers"])
                lar = [grid[a : b + 1, j].mean() for a, b in bands for j in (2, 3)]
                rows.append(
                    dict(
                        group=group,
                        mode=mode,
                        step=s,
                        match=float(source["match"]),
                        diversity=float(source["diversity"]),
                        lar=lar,
                    )
                )
    return rows


def dataset(rows):
    return [
        e
        for key in sorted({(r["group"], r["mode"]) for r in rows})
        for e in examples([r for r in rows if (r["group"], r["mode"]) == key])
    ]


def fit_folds(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.special import expit

    predictions = []
    models = {}
    for test in sorted({r["group"] for r in rows}):
        train = [r for r in rows if r["mode"] == "main" and r["group"] != test]
        held = [r for r in rows if r["group"] == test]
        y = np.array([r["onset"] for r in train])
        require(len(np.unique(y)) == 2, "No variation in training outcomes")
        spec = dict(train=sorted({r["group"] for r in train}), count=len(train), positive=int(y.sum()))
        for method in RULES:
            x = np.array([r["features"][method] for r in train])
            scale = StandardScaler().fit(x)
            model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="lbfgs").fit(
                scale.transform(x), y
            )
            require(int(model.n_iter_[0]) < 2000, "Unconverged logistic regression")
            cutoff = float(np.quantile(model.predict_proba(scale.transform(x))[:, 1], 0.75))
            w = model.coef_[0]
            intercept = float(model.intercept_[0])
            spec[method] = dict(
                mean=scale.mean_.tolist(),
                std=scale.scale_.tolist(),
                coef=w.tolist(),
                intercept=intercept,
                cutoff=cutoff,
            )
            for r in held:
                z = (np.array(r["features"][method]) - scale.mean_) / scale.scale_
                risk = float(expit(w @ z + intercept))
                predictions.append(
                    dict(
                        group=test,
                        mode=r["mode"],
                        step=r["step"],
                        target=r["target"],
                        rule=method,
                        score=risk,
                        cutoff=cutoff,
                        alert=int(risk > cutoff),
                    )
                )
        models[test] = spec
    return predictions, models


def freeze(root, pairs, dest):
    signals = read_signals(root, pairs)
    rows = dataset(signals)
    predictions, models = fit_folds(rows)
    with staged_dir(dest) as d:
        write_csv(d / "predictions.csv", predictions)
        atomic_json(d / "models.json", models)
        atomic_json(d / "inputs.json", signals)
        atomic_json(
            d / "lock.json",
            dict(
                predictions=digest(d / "predictions.csv"),
                inputs=digest(d / "inputs.json"),
                models=digest(d / "models.json"),
                series=digest(pairs / "series.csv"),
                program=digest(Path(__file__)),
            ),
        )
    print(len(rows), "forecast times,", len(predictions), "scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pairs", "dest"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    freeze(a.root, a.pairs, a.dest)
