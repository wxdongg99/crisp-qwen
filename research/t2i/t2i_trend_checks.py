"""Paired uncertainty, consecutive-vote controls and timing checks for trend comparisons."""

import argparse
from itertools import product
from pathlib import Path
import numpy as np
from research.t2i.t2i_diversity import WINDOWS, weighted_mean
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_trends import EPOCH, WIDTHS, grouped, slope, turning_points
from research.t2i.t2i_warning import RULES
from research.t2i.t2i_warning_audit import evaluate
from crisp_qwen.core.io import read, require, write_csv, staged_dir
from crisp_qwen.core.hashing import digest


def confirmed(bits, n, majority=False):
    require(n in (1, 3, 5) and len(bits) >= n, "Invalid voting window")
    need = n // 2 + 1 if majority else n
    return [sum(bits[t - n + 1 : t + 1]) >= need for t in range(n - 1, len(bits))]


def flag_rows(seq, n, majority):
    bits = [int(row["alert"]) for row in seq]
    return [
        dict(
            step=int(r["step"]),
            target=int(r["target"]),
            alert=int(yes),
            votes=sum(bits[i - n + 1 : i + 1]),
            **{k: int(r[k]) for k in ("onset", "strict", "material", "at_risk")},
        )
        for i, (r, yes) in enumerate(zip(seq[n - 1 :], confirmed(bits, n, majority)), n - 1)
    ]


def vote_effect(labels, original, filtered):
    delta = np.asarray(filtered, dtype=float) - np.asarray(original, dtype=float)
    return labels @ delta, (1.0 - labels) @ delta


def votes(source):
    """Use the original 10-step alert scores and thresholds, with no new fit."""
    panels = {}
    for r in load_csv(source / "report/decisions.csv"):
        panels.setdefault((r["mode"], r["rule"], r["group"]), []).append(r)
    rows = []
    for (mode, rule, g), seq in panels.items():
        require([int(r["step"]) for r in seq] == WINDOWS[mode][2:-1], "Prior forecast dates")
        for w in WIDTHS:
            for name in ("all", "majority"):
                rows.extend(
                    dict(group=g, mode=mode, rule=rule, vote=name, window=w, **r)
                    for r in flag_rows(seq, w // EPOCH, name == "majority")
                )
    return rows


def vote_rates(rows):
    for m, steps in WINDOWS.items():
        for rule in RULES:
            panel = [r for r in rows if r["mode"] == m and r["rule"] == rule]
            for w in WIDTHS:
                for name in ("all", "majority"):
                    for hist in (30, 50):
                        if w > hist:
                            continue
                        selected = [
                            dict(r, score=r["alert"])
                            for r in panel
                            if r["vote"] == name
                            and r["window"] == w
                            and r["step"] >= steps[hist // 10 + 1]
                        ]
                        for target in ("onset", "strict", "material"):
                            d = evaluate(selected, target)
                            yield dict(
                                mode=m,
                                rule=rule,
                                vote=name,
                                window=w,
                                history=hist,
                                target=target,
                                **{
                                    k: d[k]
                                    for k in (
                                        "n",
                                        "events",
                                        "alerts",
                                        "tp",
                                        "fp",
                                        "fn",
                                        "precision",
                                        "recall",
                                    )
                                },
                            )


def check_majority(rows, replicas):
    """Keep LAR predictions fixed. Vary generated seed samples to audit their event labels."""
    for mode, steps in WINDOWS.items():
        for hist in (30, 50):
            controls = {}
            for g in sorted({k[0] for k in replicas}):
                labels = replicas[g, mode][:, hist // EPOCH - 1 :]
                seq = [
                    r
                    for r in rows
                    if r["group"] == g
                    and r["mode"] == mode
                    and r["rule"] == "lar"
                    and r["vote"] == "majority"
                    and r["step"] >= steps[hist // EPOCH + 1]
                ]
                a, b = [[r["alert"] for r in seq if r["window"] == w] for w in (10, 30)]
                require(len(a) == len(b) == labels.shape[1], "Vote timing mismatch")
                controls[g] = vote_effect(labels, a, b)
            delta = np.array(list(controls.values())).sum(0)
            tp, fp = delta
            yield dict(
                mode=mode,
                history=hist,
                tp_lo=np.quantile(tp, 0.025),
                tp_hi=np.quantile(tp, 0.975),
                fp_lo=np.quantile(fp, 0.025),
                fp_hi=np.quantile(fp, 0.975),
                strict_gain=np.mean((tp >= 0) & (fp < 0)),
            )


def reliability(match, diversity, loss, w):
    """One bootstrap column spans both flanks. Loss images and generation seeds are separate draws."""
    require(len(match) == len(diversity) == len(loss) == 2 * w + 1, "Missing flank")

    def deltas(z):
        return w * slope(z[: w + 1]), w * slope(z[w:])

    dl, dr = deltas(diversity)
    ll, lr = deltas(loss)
    left, right = deltas(match)
    good_left = (abs(left) <= 0.05) & (np.ptp(match[: w + 1], axis=0) <= 0.10)
    good_right = (abs(right) <= 0.05) & (np.ptp(match[w:], axis=0) <= 0.10)
    d_turn = (dl > 0) & (dr < 0)
    l_turn = (ll < 0) & (lr > 0)
    return dict(
        loss_support=float(l_turn.mean()),
        diversity_support=float(d_turn.mean()),
        joint_support=float(l_turn.mean() * d_turn.mean()),
        plateau_support=float(good_left.mean()),
        both_support=float((good_left & good_right).mean()),
        all_support=float(l_turn.mean() * (good_left & good_right & d_turn).mean()),
    )


def bootstrap(source, dense, outcomes, replicas):
    index = {(r["group"], r["mode"], r["step"]): r for r in load_csv(source / "canvas/series.csv")}
    # Preserve all four noise levels together; exhaust the 3^3 ordered resamples of held-out originals.
    draws = np.array(list(product(range(3), repeat=3)))
    for i, c in enumerate(read(dense / "plan.json")["cases"]):
        g = c["group"]
        held = read(dense / "heldout" / f"{i}.json")
        require(held["group"] == g, "Wrong product")
        losses = {(r["kind"], r["step"]): r for r in held["results"]}
        for mode, dates in WINDOWS.items():
            dmat = []
            mmat = []
            lmat = []
            prev = None
            for s in dates:
                item = index[g, mode, str(s)]
                n = int(item["count"])
                if prev is None:
                    prev = (n, item["seed"])
                    weights = np.random.default_rng(4127 + i).multinomial(n, [1 / n] * n, size=4000)
                require(prev == (n, item["seed"]), "Changed draws")
                f = source / "canvas" / item["file"]
                require(digest(f) == item["sha"], "Changed pair matrix")
                with np.load(f, allow_pickle=False) as z:
                    mmat.append(weights @ z["match"] / n)
                    dmat.append(weighted_mean(z["dist"], weights))
                v = losses[item["kind"], s]
                require(
                    v["weight"] == item["weight"]
                    and abs(v["mse"] - outcomes[g, mode, s]["loss"]) < 1e-10,
                    "Mismatched validation loss",
                )
                values = np.asarray(v["loss"]).mean(axis=1)
                require(len(values) == 3, "Unexpected number of held-out masks")
                lmat.append(values[draws].mean(axis=1))
            conflict = (np.diff(mmat, axis=0) > 1.0e-12) & (np.diff(dmat, axis=0) < -1.0e-12)
            replicas[g, mode] = (conflict[2:] & ~conflict[1:-1]).T
            seq = [outcomes[g, mode, t] for t in dates]
            for width in WIDTHS:
                w = width // EPOCH
                for j, row in enumerate(turning_points(seq, width)):
                    args = [np.array(q[j : j + 2 * w + 1]) for q in (mmat, dmat, lmat)]
                    yield dict(group=g, mode=mode, **row, **reliability(*args, w))


def assess(args):
    require(
        digest(args.source / "report/stages.csv") == read(args.study / "report/evidence.json")["stages"],
        "Score panel drift",
    )
    require(
        digest(args.source / "report/decisions.csv")
        == read(args.study / "report/evidence.json")["original"],
        "Decision drift",
    )
    locked = read(args.study / "locked/lock.json")
    require(digest(args.source / "locked/inputs.json") == locked["source"], "Trend inputs changed")
    x = grouped(read(args.source / "locked/inputs.json"))
    s = {
        (r["group"], r["mode"], int(r["step"])): float(r["loss"])
        for r in load_csv(args.source / "report/stages.csv")
    }
    panel = {
        (g, m, r["step"]): dict(r, loss=s[g, m, r["step"]]) for (g, m), seq in x.items() for r in seq
    }
    replicas = {}
    results = list(bootstrap(args.source, args.dense, panel, replicas))
    base = load_csv(args.study / "report/turns.csv")
    results.sort(key=lambda r: (r["group"], r["mode"], r["window"], r["step"]))
    require(
        len(base) == len(results)
        and all(all(str(r[k]) == v for k, v in b.items()) for b, r in zip(base, results)),
        "Joint turn mismatch",
    )
    with staged_dir(args.out) as out:
        write_csv(out / "uncertainty.csv", results)
        raw = votes(args.source)
        write_csv(out / "votes.csv", list(vote_rates(raw)))
        write_csv(out / "alerts.csv", raw)
        write_csv(out / "majority_check.csv", list(check_majority(raw, replicas)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "study", "dense", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    assess(p.parse_args())
