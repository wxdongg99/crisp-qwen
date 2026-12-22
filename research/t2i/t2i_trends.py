"""Compare trailing trend lengths with a common next-checkpoint horizon and held-out defects."""

import argparse
from pathlib import Path
from statistics import mean
import numpy as np

from research.t2i.t2i_diversity import WINDOWS
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_warning import RULES, examples, fit_folds
from research.t2i.t2i_warning_audit import check_lock, evaluate, rotation
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest

WIDTHS = (10, 30, 50)
EPOCH = 10
TARGETS = ("onset", "strict", "material")
DESIGNS = {"common": (WIDTHS, 50), "short": ((10, 30), 30), "natural": (WIDTHS, None)}


def slope(values):
    """OLS with the x axis in units of one observation (ten updates)."""
    v = np.asarray(values, dtype=float)
    require(len(v) >= 2 and np.isfinite(v).all(), "Invalid fit")
    x = np.arange(len(v)) - (len(v) - 1) / 2
    return (x @ v) / (x @ x)


def trend_features(prefix):
    def fit(k):
        y = [e[k] for e in prefix]
        return slope(y[:-1]), slope(y[1:])

    earlier, v = fit("lar")
    lar = [*v, *(v - earlier)]
    masks = [*fit("match"), *fit("diversity")]
    return dict(lar=lar, masks=masks, combined=lar + masks, time=[prefix[-1]["step"]])


def series(seq, width, common):
    """Keep targets fixed. Left edge allows the previous and current trailing fits."""
    require(width in WIDTHS and common >= width and common in WIDTHS, "Bad comparison window")
    rows = examples(seq)
    q = width // EPOCH
    out = []
    for i, r in enumerate(rows, 2):
        if i < common // EPOCH + 1:
            continue
        if width != 10:
            r["features"] = trend_features(seq[i - q - 1 : i + 1])
        out.append(r)
    return out


def turning_points(seq, width):
    """Two-sided retrospective fit. Timing is recorded at both center and confirmation."""
    require(
        width in WIDTHS and all(b["step"] == a["step"] + EPOCH for a, b in zip(seq, seq[1:])),
        "Unexpected gap",
    )
    w = width // EPOCH
    result = []
    for i in range(w, len(seq) - w):
        r = dict(window=width, step=seq[i]["step"], known=seq[i + w]["step"])
        for name in ("match", "diversity", "loss"):
            for suffix, pts in [("before", seq[i - w : i + 1]), ("after", seq[i : i + w + 1])]:
                v = [row[name] for row in pts]
                r[name + "_" + suffix] = float(slope(v) * w)
                if name == "match":
                    r["span_" + suffix] = float(max(v) - min(v))
        l0, l1 = r["loss_before"], r["loss_after"]
        d0, d1 = r["diversity_before"], r["diversity_after"]
        r.update(
            joint=int(l0 < 0 < l1 and d0 > 0 > d1), worse=int(l1 > max(0.0, l0) and d1 < min(0.0, d0))
        )
        for tol in (0.03, 0.05, 0.10):
            for suffix in ("before", "after"):
                flag = abs(r["match_" + suffix]) <= tol and r["span_" + suffix] <= tol * 2
                k = (
                    "stable"
                    + ("" if tol == 0.05 else str(round(tol * 100)))
                    + ("" if suffix == "before" else "_after")
                )
                r[k] = int(flag)
        result.append(r)
    return result


def grouped(signals):
    return {
        (g, m): [r for r in signals if r["group"] == g and r["mode"] == m]
        for g in sorted({r["group"] for r in signals})
        for m in sorted(WINDOWS)
    }


def freeze(src, out):
    lock = src / "locked"
    check_lock(src / "canvas", lock)
    sequences = grouped(read(lock / "inputs.json"))
    preds = []
    weights = {}
    for design, (widths, history) in DESIGNS.items():
        for w in widths:
            data = [r for seq in sequences.values() for r in series(seq, w, history or w)]
            rows, models = fit_folds(data)
            if design == "natural" and w == 10:
                old = load_csv(lock / "predictions.csv")
                require(
                    len(old) == len(rows)
                    and all(all(str(value) == r[k] for k, value in p.items()) for p, r in zip(rows, old)),
                    "Ten-step control changed",
                )
            weights[f"{design}-{w}"] = models
            preds.extend(dict(design=design, window=w, **r) for r in rows)
    with staged_dir(out) as d:
        write_csv(d / "predictions.csv", preds)
        atomic_json(d / "models.json", weights)
        atomic_json(
            d / "lock.json",
            dict(
                source=digest(lock / "inputs.json"),
                predictions=digest(d / "predictions.csv"),
                models=digest(d / "models.json"),
            ),
        )


def quota(rows, k):
    """Mean hits at fixed total count. Average ties at the boundary; post-hoc ranking only."""
    if not k:
        return 0.0
    threshold = sorted((r["score"] for r in rows), reverse=True)[k - 1]
    above = [r for r in rows if r["score"] > threshold]
    tied = [r for r in rows if r["score"] == threshold]
    return sum(r["onset"] for r in above) + (k - len(above)) * mean(r["onset"] for r in tied)


def summarize(decisions):
    reports = []
    for design, (widths, _) in DESIGNS.items():
        for mode in WINDOWS:
            for rule in RULES:
                subset = [
                    r
                    for r in decisions
                    if r["design"] == design and r["mode"] == mode and r["rule"] == rule
                ]
                reference = [r for r in subset if r["window"] == 10]
                for w in widths:
                    raw = [r for r in subset if r["window"] == w]
                    eligible = {(r["group"], r["step"]) for r in raw}
                    ctrl = [r for r in reference if (r["group"], r["step"]) in eligible]
                    require(
                        [(r["group"], r["step"], r["onset"]) for r in ctrl]
                        == [(r["group"], r["step"], r["onset"]) for r in raw],
                        "Unpaired dates",
                    )
                    if design != "natural":
                        require(len(raw) == len(reference), "Mismatched denominators")
                    groups = [
                        [r for r in raw if r["group"] == g] for g in sorted({r["group"] for r in raw})
                    ]
                    for label in TARGETS:
                        rates = evaluate(raw, label)
                        base = evaluate(ctrl, label)
                        negatives = rates["n"] - rates["events"]
                        reports.append(
                            dict(
                                design=design,
                                mode=mode,
                                rule=rule,
                                target=label,
                                window=w,
                                **rates,
                                fpr=rates["fp"] / negatives if negatives else None,
                                delta_fp=rates["fp"] - base["fp"],
                                delta_tp=rates["tp"] - base["tp"],
                                quota=base["alerts"] if label == "onset" else None,
                                quota_tp=quota(raw, base["alerts"]) if label == "onset" else None,
                                shift_ge=rotation(groups, label) if label == "onset" else None,
                            )
                        )
    return reports


def assess(src, lock, out):
    hashes = read(lock / "lock.json")
    require(
        digest(src / "locked/inputs.json") == hashes["source"]
        and digest(lock / "predictions.csv") == hashes["predictions"]
        and digest(lock / "models.json") == hashes["models"],
        "Prediction inputs changed",
    )
    sequences = grouped(read(src / "locked/inputs.json"))
    measured = {(r["group"], r["mode"], int(r["step"])): r for r in load_csv(src / "report/stages.csv")}
    labels = {}
    turns = []
    for (g, m), seq in sequences.items():
        points = []
        for r in seq:
            obs = measured[g, m, r["step"]]
            require(
                all(abs(r[k] - float(obs[k])) < 1e-10 for k in ("match", "diversity")),
                "Changed mask score",
            )
            points.append(dict(r, loss=float(obs["loss"])))
        for w in WIDTHS:
            turns.extend(dict(group=g, mode=m, **v) for v in turning_points(points, w))
        for row in examples(seq):
            labels[g, m, row["step"]] = row
    decisions = []
    for r in load_csv(lock / "predictions.csv"):
        row = labels[r["group"], r["mode"], int(r["step"])]
        require(
            row["target"] == int(r["target"])
            and int(r["alert"]) == int(float(r["score"]) > float(r["cutoff"])),
            "Wrong alert identity",
        )
        decisions.append(
            dict(
                design=r["design"],
                window=int(r["window"]),
                rule=r["rule"],
                alert=int(r["alert"]),
                score=float(r["score"]),
                cutoff=float(r["cutoff"]),
                **{k: v for k, v in row.items() if k != "features"},
            )
        )
    require(
        len({(r["group"], r["mode"], r["step"], r["rule"], r["window"], r["design"]) for r in decisions})
        == len(decisions),
        "Duplicate results",
    )
    with staged_dir(out) as d:
        atomic_json(
            d / "evidence.json",
            dict(stages=digest(src / "report/stages.csv"), original=digest(src / "report/decisions.csv")),
        )
        write_csv(d / "decisions.csv", decisions)
        write_csv(d / "rates.csv", summarize(decisions))
        write_csv(d / "turns.csv", turns)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "assess"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.action == "freeze":
        freeze(args.source, args.lock)
    else:
        require(args.out is not None, "Specify --out")
        assess(args.source, args.lock, args.out)
