"""Lock training-only LoRA diagnostics, then test on the two archived mask-generation panels."""

import argparse
import csv
from itertools import permutations
from pathlib import Path
from statistics import mean

import numpy as np

from research.t2i.t2i_spectra import policy, log_changes
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest

STEPS = list(range(200, 1001, 100))
LEVELS = ["875", "625", "375", "125"]


def exchange(table, steps, field):
    """Exact product-stratified time randomization. Each permutation has the same total cost."""
    values = np.array([0.0])
    observed = sum(table[g][s][field] for g, s in steps.items())
    for cat in sorted({g.split("/")[0] for g in steps}):
        keys = [g for g in steps if g.split("/")[0] == cat]
        choices = sorted(set(permutations(steps[g] for g in keys)))
        totals = np.array([sum(table[g][s][field] for g, s in zip(keys, order)) for order in choices])
        values = (values[:, None] + totals).ravel()
    return dict(
        observed=observed / len(steps),
        random=float(values.mean()) / len(steps),
        p_ge=float(np.mean(values >= observed - 1e-10)),
        assignments=len(values),
    )


def residual(data):
    x = np.asarray(data, float)
    return x - x.mean(axis=0) - x.mean(axis=1, keepdims=True) + x.mean()


def series(record):
    """One row per stage, keeping the four ordered sigmas separate."""
    rows = record["rows"]
    require(
        [r["step"] for r in rows] == [0, 100, *STEPS] and record["sigma"] == [0.875, 0.625, 0.375, 0.125],
        "Incomplete probe",
    )
    ranks = [mean(m["rank"] for m in r["layers"]) if r["layers"] else None for r in rows]
    clean = [r["clean_rank"] for r in rows]
    rv, ra = log_changes(ranks)
    cv, ca = log_changes(clean)
    points = []
    for i, r in enumerate(rows):
        layers = r["layers"]
        require(
            len(layers) == (128 if i else 0)
            and all(abs(sum(v["p"]) - 1) < 1e-6 and 1 - 1e-8 <= v["rank"] <= 4.00001 for v in layers),
            "Missing or invalid update",
        )
        c = r["changes"]
        cos = c["cos"] if c else [None] * 4
        shares = c["share"] if c else [None] * 4
        m = np.array([v["lar"] for v in layers]).mean(axis=0).tolist() if layers else [None] * 4
        row = dict(
            group=record["group"],
            step=r["step"],
            weight=r["weight"],
            rank=ranks[i],
            clean=clean[i],
            speed=rv[i],
            acc=ra[i],
            clean_speed=cv[i],
            clean_acc=ca[i],
            first=mean(v["p"][0] for v in layers) if layers else None,
            norm=float(np.sqrt(sum(v["energy"] for v in layers))) if layers else None,
            head=r["lar"],
            alignment=mean(m) if layers else None,
            pooled=c["pooled"] if c else None,
            balanced=mean(cos) if c else None,
            high=mean(cos[:2]) if c else None,
            low=mean(cos[2:]) if c else None,
        )
        for j, key in enumerate(LEVELS):
            row["cos" + key] = cos[j]
            row["share" + key] = shares[j]
            row["clean" + key] = r["clean"][j]
            row["lar" + key] = m[j]
        for j, key in enumerate("qkvo"):
            row["rank_" + key] = mean(v["rank"] for v in layers[j::4]) if layers else None
        points.append(row)
    return points


def signal_points(detail):
    return [
        dict(
            step=r["step"],
            rank=r["rank"],
            clean=r["clean"],
            cos=[r["cos" + k] for k in LEVELS] if r["step"] >= 200 else None,
            pooled=r["pooled"],
        )
        for r in detail
    ]


def freeze(probes, dest):
    traces = []
    choices = {}
    checks = {}
    for file in sorted(probes.glob("*.json")):
        rec = read(file)
        g = rec["group"]
        require(g not in choices and file.stem == g.replace("/", "-"), "Group identity")
        detail = series(rec)
        points = signal_points(detail)
        signals = policy(points)
        for end in range(1, len(points) + 1):
            cutoff = points[end - 1]["step"]
            require(
                policy(points[:end])
                == {k: (t if t and t <= cutoff else None) for k, t in signals.items()},
                "Non-causal signal",
            )
        choices[g] = signals
        traces.extend(detail)
        checks[g] = digest(file)
    require(len(choices) == 28, "Missing training probes")
    with staged_dir(dest) as folder:
        atomic_json(folder / "predictions.json", choices)
        write_csv(folder / "signals.csv", traces)
        atomic_json(
            folder / "lock.json",
            dict(
                probes=checks,
                predictions=digest(folder / "predictions.json"),
                signals=digest(folder / "signals.csv"),
                policy=digest(Path(__file__).with_name("t2i_spectra.py")),
            ),
        )


def locked(folder):
    lock = read(folder / "lock.json")
    require(
        lock["predictions"] == digest(folder / "predictions.json")
        and lock["signals"] == digest(folder / "signals.csv"),
        "Changed decision record",
    )
    return read(folder / "predictions.json")


def load_csv(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def outcomes(root, part, templates):
    from research.t2i.t2i_transfer import generation_score

    source = root / ("analysis/sweep.csv" if part == "prior" else "report/main_outcomes.csv")
    labels = read(root / "protocol.json")["labels"]
    out = {}
    for r in load_csv(source):
        g, s = r["group"], int(r["step"])
        require(
            g in labels and s in STEPS and int(r["n"]) == 64 and int(r["seed"]) == 17001,
            "Unpaired generation",
        )
        key = f"main-{labels.index(g)}-{s}"
        t = read(templates / (g.replace("/", "-") + f"-{s}.json"))
        require(
            t["group"] == g
            and t["step"] == s
            and t["stats"] == digest(root / "stats" / (key + ".csv"))
            and t["source"] == digest(root / "results" / key / "result.json"),
            "Changed templates",
        )
        scores = {
            k: float(r[k])
            for k in (
                "val_loss",
                "shape",
                "fresh",
                "valid_rate",
                "area_fit",
                "w1_pp",
                "area_p50",
                "ref_p50",
            )
        }
        scores.update(
            quality=generation_score(scores),
            near=int(r["near"]) / 64,
            collision=t["collision"],
            coverage=t["coverage"],
            dominant=t["dominant"],
            digest=t["weight"],
        )
        require(
            (g, s) not in out
            and (part == "prior" or abs(scores["quality"] - float(r["quality"])) < 1e-9),
            "Inconsistent score",
        )
        out[g, s] = scores
    require(set(out) == {(g, s) for g in labels for s in STEPS}, "Panel missing stages")
    return out


def summarize(data, methods, part):
    table = {}
    for row in data:
        if row["part"] == part:
            table.setdefault(row["group"], {})[row["step"]] = row
    rows = []
    for name in [*next(iter(methods.values())), *map(str, STEPS)]:
        steps = {g: int(name) if name.isdecimal() else methods[g][name] or 1000 for g in table}
        scores = [table[g][s] for g, s in steps.items()]
        avg = {
            k: mean(r[k] for r in scores)
            for k in (
                "quality",
                "shape",
                "fresh",
                "valid_rate",
                "near",
                "collision",
                "coverage",
                "val_loss",
                "regret",
                "w1_pp",
            )
        }
        ex = exchange(table, steps, "quality")
        paired = np.array([table[g][s]["quality"] - table[g][1000]["quality"] for g, s in steps.items()])
        boot = np.random.default_rng(9917).choice(paired, size=(10000, len(paired))).mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(
            dict(
                part=part,
                rule=name,
                groups=len(steps),
                steps=sum(steps.values()),
                early=sum(s < 1000 for s in steps.values()),
                fallback=sum(methods[g][name] is None for g in steps) if not name.isdecimal() else None,
                **avg,
                hit=sum(abs(s - table[g][s]["best_mse"]) <= 100 for g, s in steps.items()),
                exchange=ex["random"],
                excess=avg["quality"] - ex["random"],
                p_ge=ex["p_ge"],
                assignments=ex["assignments"],
                delta1000=float(paired.mean()),
                low=float(lo),
                high=float(hi),
            )
        )
    return rows


def lagged(x, y, mode):
    """The same 1k endpoint cancels under demeaning. Use next-step gains for within-group tests."""
    if mode == "next":
        return x[:, :-1], np.diff(y, axis=1)
    if mode == "increments":
        return np.diff(x, axis=1), np.diff(y, axis=1)
    if mode == "remaining":
        return x[:, :-1], y[:, -1:] - y[:, :-1]
    require(mode == "level", "Unknown association mode")
    return x, y


def correlations(rows, part):
    table = {(r["group"], r["step"]): r for r in rows if r["part"] == part}
    groups = sorted({g for g, s in table})
    results = []
    for feature in (
        "rank",
        "first",
        "clean",
        "acc",
        "clean_acc",
        "speed",
        "norm",
        "alignment",
        "head",
        "pooled",
        "balanced",
        "high",
        "low",
        *("cos" + k for k in LEVELS),
        *("lar" + k for k in LEVELS),
        *("rank_" + k for k in "qkvo"),
    ):
        for metric in ("shape", "near", "collision", "fresh", "quality", "val_loss"):
            for mode in ("level", "next", "increments", "remaining"):
                steps = [s for s in STEPS if all(table[g, s][feature] is not None for g in groups)]
                x = np.array([[table[g, s][feature] for s in steps] for g in groups])
                y = np.array([[table[g, s][metric] for s in steps] for g in groups])
                x, y = lagged(x, y, mode)

                def corr(a, b):
                    return (
                        float(np.corrcoef(a.flatten(), b.flatten())[0, 1])
                        if a.std() > 1e-12 and b.std() > 1e-12
                        else None
                    )

                results.append(
                    dict(
                        part=part,
                        feature=feature,
                        outcome=metric,
                        mode=mode,
                        n=x.size,
                        raw=corr(x, y),
                        within=corr(residual(x), residual(y)) if mode != "remaining" else None,
                    )
                )
    return results


def assess(args):
    folder = args.lock
    methods = locked(folder)
    obs = []
    for part, root in [("prior", args.sweep), ("transfer", args.transfer)]:
        table = outcomes(root, part, args.templates)
        for r in load_csv(folder / "signals.csv"):
            g, s = r["group"], int(r["step"])
            if (g, s) not in table:
                continue
            r = dict(
                {
                    k: float(v) if v else None
                    for k, v in r.items()
                    if k not in ("group", "step", "weight")
                },
                group=g,
                step=s,
                weight=r["weight"],
            )
            val = table[g, s].copy()
            require(val.pop("digest") == r["weight"], "Probe weight differs from generated mask")
            best = min(STEPS, key=lambda t: table[g, t]["val_loss"])
            obs.append(
                dict(
                    part=part,
                    **r,
                    **val,
                    regret=val["val_loss"] / table[g, best]["val_loss"] - 1,
                    best_mse=best,
                )
            )
    require(len(obs) == 252 and set(methods) == {r["group"] for r in obs}, "Panel coverage")
    with staged_dir(args.out) as dest:
        write_csv(dest / "outcomes.csv", obs)
        write_csv(
            dest / "rules.csv", [x for p in ["prior", "transfer"] for x in summarize(obs, methods, p)]
        )
        write_csv(
            dest / "associations.csv", [x for p in ["prior", "transfer"] for x in correlations(obs, p)]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, fields in {
        "freeze": ("probes", "lock"),
        "assess": ("sweep", "transfer", "templates", "lock", "out"),
    }.items():
        p = sub.add_parser(name)
        for field in fields:
            p.add_argument("--" + field, type=Path, required=True)
    a = parser.parse_args()
    if a.mode == "freeze":
        freeze(a.probes, a.lock)
    else:
        assess(a)
