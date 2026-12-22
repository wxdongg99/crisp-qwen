"""Evaluate frozen T2I alarms, attach held-out MSE and quantify paired sampling uncertainty."""

import argparse
from pathlib import Path
import numpy as np
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_dense_analysis import trace, layer_grid
from research.t2i.t2i_diversity import WINDOWS, weighted_mean
from research.t2i.t2i_warning import RULES, dataset, read_signals
from crisp_qwen.core.io import read, require, write_csv, staged_dir
from crisp_qwen.core.hashing import digest

TARGETS = ("onset", "joint", "strict", "material", "far")


def check_lock(pairs, lock):
    spec = read(lock / "lock.json")
    for k in ("inputs", "models", "predictions", "series"):
        path = (pairs if k == "series" else lock) / (
            k + (".csv" if k in ("predictions", "series") else ".json")
        )
        require(digest(path) == spec[k], "Modified locked file " + k)


def paired(hits, mats, repeats=4000):
    """One weight vector spans all checkpoints of a draw panel; never count pairs as iid."""
    n = len(hits[0])
    weights = np.random.default_rng(4127).multinomial(n, [1 / n] * n, size=repeats)
    changes = []
    last = None
    for v, m in zip(hits, mats):
        a = weights @ v / n
        b = weighted_mean(m, weights)
        r = dict(lo_m=None, hi_m=None, lo_d=None, hi_d=None, support=None)
        if last is not None:
            dm = a - last[0]
            dd = b - last[1]
            ok = np.isfinite(dd)
            r["lo_m"], r["hi_m"] = np.quantile(dm[ok], [0.025, 0.975])
            r["lo_d"], r["hi_d"] = np.quantile(dd[ok], [0.025, 0.975])
            r["support"] = float(((dm[ok] > 0) & (dd[ok] < 0)).mean())
        changes.append(r)
        last = a, b
    return changes


def evaluate(rows, label):
    from sklearn.metrics import roc_auc_score, average_precision_score

    x = [r for r in rows if r[label] is not None]
    target = np.array([r[label] for r in x], int)
    scores = np.array([r["score"] for r in x])
    alerts = np.array([r["alert"] for r in x], int)
    n, events, total, tp = len(x), int(target.sum()), int(alerts.sum()), int(target @ alerts)
    return dict(
        n=n,
        events=events,
        alerts=total,
        tp=tp,
        fp=total - tp,
        fn=events - tp,
        rate=events / n if n else None,
        precision=tp / total if total else None,
        recall=tp / events if events else None,
        auc=roc_auc_score(target, scores) if 0 < events < n else None,
        ap=average_precision_score(target, scores) if events else None,
    )


def rotation(groups, label):
    """Conditional check. Rotate events inside each trace, holding predictions fixed."""
    totals = np.array([0])
    observed = 0
    for records in groups:
        data = [r for r in records if r[label] is not None]
        truth = np.array([r[label] for r in data])
        alarms = np.array([r["alert"] for r in data])
        hits = np.array([np.roll(truth, j) @ alarms for j in range(len(truth))])
        totals = (totals[:, None] + hits).ravel()
        observed += hits[0]
    return float(np.mean(totals >= observed))


def summaries(decisions):
    result = []
    for mode in WINDOWS:
        for key in RULES:
            subset = [r for r in decisions if r["mode"] == mode and r["rule"] == key]
            by = {g: [r for r in subset if r["group"] == g] for g in sorted({r["group"] for r in subset})}
            for target in TARGETS:
                scores = [evaluate(v, target) for v in by.values()]

                def macro(k):
                    valid = [r[k] for r in scores if r[k] is not None]
                    return float(np.mean(valid)) if valid else None

                result.append(
                    dict(
                        mode=mode,
                        rule=key,
                        target=target,
                        **evaluate(subset, target),
                        macro_auc=macro("auc"),
                        macro_ap=macro("ap"),
                        auc_groups=sum(v["auc"] is not None for v in scores),
                        shift_ge=rotation(by.values(), target),
                    )
                )
    return result


def measurements(args, inputs):
    records = {
        (v["group"], v["mode"], int(v["step"])): v
        for v in load_csv(args.pairs / "series.csv")
        if v["mode"] in WINDOWS and v["step"] != "old700"
    }
    points = []
    for idx, c in enumerate(read(args.root / "plan.json")["cases"]):
        g = c["group"]
        held = read(args.root / "heldout" / f"{idx}.json")
        require(held["group"] == g, "Unexpected post-hoc evaluation")
        lookup = {(r["kind"], r["step"]): r for r in held["results"]}
        for mode, steps in WINDOWS.items():
            seq = [r for r in inputs if r["group"] == g and r["mode"] == mode]
            require([v["step"] for v in seq] == steps, "Incomplete probe sequence")
            rows = []
            hits = []
            mats = []
            for v in seq:
                s = v["step"]
                info = records[g, mode, s]
                path = args.pairs / info["file"]
                require(digest(path) == info["sha"], "Changed distance matrix")
                with np.load(path, allow_pickle=False) as z:
                    mat, match = z["dist"], z["match"]
                require(
                    match.shape == (int(info["count"]),)
                    and abs(match.mean() - v["match"]) < 1e-9
                    and abs(np.nanmean(mat) - v["diversity"]) < 1e-9,
                    "Mismatched stage",
                )
                good = match == 1
                conditional = mat[good][:, good]
                scores = lookup[info["kind"], s]
                loss = np.asarray(scores["loss"])
                require(
                    loss.shape == (3, 4)
                    and np.isfinite(loss).all()
                    and abs(loss.mean() - scores["mse"]) < 1e-10
                    and scores["weight"] == info["weight"],
                    "Validation binding",
                )
                prev = rows[-1] if rows else None
                rows.append(
                    dict(
                        group=g,
                        mode=mode,
                        step=s,
                        weight=info["weight"],
                        n=len(match),
                        valid=int(info["valid"]),
                        usable=int(info["normalized"]),
                        pairs=int(info["pairs"]),
                        match=v["match"],
                        diversity=v["diversity"],
                        near=float(info["near_pairs"]),
                        matched=int(good.sum()),
                        matched_diversity=float(np.nanmean(conditional))
                        if np.isfinite(conditional).any()
                        else None,
                        loss=float(loss.mean()),
                        loss875=float(loss[:, 0].mean()),
                        loss625=float(loss[:, 1].mean()),
                        loss375=float(loss[:, 2].mean()),
                        loss125=float(loss[:, 3].mean()),
                        loss_change=float(loss.mean() - prev["loss"]) if prev else None,
                        dm=v["match"] - prev["match"] if prev else None,
                        dd=v["diversity"] - prev["diversity"] if prev else None,
                    )
                )
                hits.append(match)
                mats.append(mat)
            for row, boot in zip(rows, paired(hits, mats)):
                points.append(dict(row, **boot))
    return points


def audit(args):
    check_lock(args.pairs, args.lock)
    inputs = read(args.lock / "inputs.json")
    require(inputs == read_signals(args.root, args.pairs), "New training probes")
    points = measurements(args, inputs)
    idx = {(r["group"], r["mode"], r["step"]): r for r in points}
    obs = {(r["group"], r["mode"], r["step"]): r for r in dataset(inputs)}
    decisions = []
    for p in load_csv(args.lock / "predictions.csv"):
        step = int(p["step"])
        g = p["group"]
        m = p["mode"]
        rec = obs[g, m, step]
        require(int(p["target"]) == step + 10 == rec["target"], "Lookahead drift")
        prev = idx[g, m, step]
        after = idx[g, m, step + 10]
        decisions.append(
            dict(
                **{k: v for k, v in rec.items() if k != "features"},
                rule=p["rule"],
                score=float(p["score"]),
                alert=int(p["alert"]),
                cutoff=float(p["cutoff"]),
                loss=prev["loss"],
                prior_delta_loss=prev["loss_change"],
                next_delta_loss=after["loss_change"],
                support=after["support"],
            )
        )
    require(
        len(set((r["group"], r["mode"], r["step"], r["rule"]) for r in decisions))
        == len(decisions)
        == len(obs) * len(RULES),
        "Wrong decision coverage",
    )
    with staged_dir(args.out) as out:
        write_csv(out / "stages.csv", points)
        write_csv(out / "decisions.csv", decisions)
        write_csv(out / "rates.csv", summaries(decisions))
        write_csv(out / "layers.csv", layer_analysis(args.root, points, obs))
        write_csv(out / "loss.csv", loss_analysis(points, obs))
    print(len(points), "points", len(obs), "opportunities", len(decisions), "predictions")


def covariance(a, b):
    """Columnwise Pearson correlations. Constant columns are returned as missing."""
    a = np.asarray(a, dtype=float)
    x = a.reshape(len(a), -1) - np.mean(a.reshape(len(a), -1), axis=0)
    y = np.asarray(b) - np.mean(b)
    den = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
    return np.divide(y @ x, den, out=np.full_like(den, np.nan), where=den > 1e-14)


def finite(x):
    return float(x) if np.isfinite(x) else None


def loss_analysis(points, obs):
    out = []
    for g, m in sorted({k[:2] for k in obs}):
        seq = [r for r in points if r["group"] == g and r["mode"] == m]
        lo = min(seq, key=lambda r: r["loss"])
        events = np.array([v["onset"] for (c, mode, _), v in obs.items() if c == g and mode == m], bool)
        loss = np.array([r["loss"] for r in seq])
        d = np.diff(loss)
        earlier = d[1:-1]
        later = d[2:]
        require(len(earlier) == len(events), "Loss chronology")
        row = dict(
            group=g,
            mode=m,
            minimum=lo["step"],
            minimum_loss=lo["loss"],
            match=lo["match"],
            diversity=lo["diversity"],
            n=len(events),
            events=int(events.sum()),
            up_before=int((earlier > 0).sum()),
            up_before_hit=int((events & (earlier > 0)).sum()),
            up_during_hit=int((events & (later > 0)).sum()),
            delta_before_event=finite(np.mean(earlier[events])) if events.any() else None,
        )
        for col in ("match", "diversity"):
            y = np.array([r[col] for r in seq])
            row["corr_" + col] = finite(covariance(loss, y)[0])
            row["change_" + col] = finite(covariance(d, np.diff(y))[0])
            row["lead_" + col] = finite(covariance(d[:-1], np.diff(y)[1:])[0])
        out.append(row)
    return out


def layer_analysis(root, points, obs):
    """Explore all 32 x 4 projections without amending the locked warning models."""
    out = []
    for idx, case in enumerate(read(root / "plan.json")["cases"]):
        g = case["group"]
        main = trace(root, g)
        branch = read(root / "heldout" / f"{idx}.json")["diagnostics"]
        for mode, steps in WINDOWS.items():
            seq = [r for r in points if r["group"] == g and r["mode"] == mode]
            slots = {r["step"]: r for r in (branch if mode == "branch" else main)}
            raw = np.stack([layer_grid(slots[s]["layers"]).mean(2) for s in steps])
            targets = {col: np.diff([r[col] for r in seq])[2:] for col in ("match", "diversity", "loss")}
            targets["onset"] = [obs[g, mode, s]["onset"] for s in steps[2:-1]]
            for order, name in [(0, "level"), (1, "speed"), (2, "acceleration")]:
                x = np.diff(raw, n=order, axis=0)[2 - order : -1]
                coeff = {k: covariance(x, y) for k, y in targets.items()}
                for n in range(128):
                    out.append(
                        dict(
                            group=g,
                            mode=mode,
                            signal=name,
                            block=n // 4,
                            projection="qkvo"[n % 4],
                            n=len(x),
                            **{k: finite(v[n]) for k, v in coeff.items()},
                        )
                    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pairs", "lock", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    audit(p.parse_args())
