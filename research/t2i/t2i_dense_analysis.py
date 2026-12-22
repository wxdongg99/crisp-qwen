"""Aggregate causal ten-step LAR, velocities and accelerations separately for each trajectory."""

import argparse
from pathlib import Path
from statistics import mean
import numpy as np
from research.t2i.t2i_dense_probe import collapse
from research.t2i.t2i_dense_train import STEPS, FOCUS
from research.t2i.t2i_dense_render import select_steps
from crisp_qwen.core.io import read, require, staged_dir, write_csv, atomic_json
from crisp_qwen.core.hashing import digest


def differences(series):
    """Units per 10 updates. A backward difference never leads its timestamp."""
    require(len(series) > 0, "Empty series")
    v = [None] + [b - a for a, b in zip(series, series[1:])]
    a = [None] * min(2, len(series)) + [b - a for a, b in zip(v[1:], v[2:])]
    return v, a


def paired(a, b, k):
    require(
        a and [r["seed"] for r in a] == [r["seed"] for r in b] and len({r["seed"] for r in a}) == len(a),
        "Unmatched draws",
    )
    d = np.array([r[k] - q[k] for q, r in zip(a, b)])
    lo, hi = np.quantile(
        np.random.default_rng(4701).choice(d, size=(10000, len(d))).mean(1), [0.025, 0.975]
    )
    return dict(
        delta=float(d.mean()),
        better=int((d > 0).sum()),
        worse=int((d < 0).sum()),
        same=int((d == 0).sum()),
        low=float(lo),
        high=float(hi),
    )


def layer_grid(layers):
    values = np.array([x["lar"] for x in layers])
    require(values.shape == (128, 4) and np.isfinite(values).all(), "Layer coverage changed")
    return values.reshape(32, 4, 4)


def with_derivatives(series, keys):
    require(
        all(b["step"] == a["step"] + 10 for a, b in zip(series, series[1:])), "Cannot bridge checkpoints"
    )
    for k in keys:
        v, a = differences([r[k] for r in series])
        for row, speed, acc in zip(series, v, a):
            row["v_" + k] = speed
            row["a_" + k] = acc


def lead(feature, scores):
    """Correlation against improvement ending now or one interval later."""

    def corr(x, y):
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    require(len(feature) == len(scores) >= 4, "Unpaired series")
    increments = np.diff(scores)
    return dict(same=corr(feature[1:], increments), next=corr(feature[:-1], increments))


def trace(work, group):
    all_rows = []
    for end in STEPS[9::10]:
        item = read(work / "traces/probes" / (group.replace("/", "-") + f"-{end}.json"))
        require(item["group"] == group and item["end"] == end, "Wrong trace")
        all_rows.extend(item["rows"])
    require([r["step"] for r in all_rows] == [0, *STEPS], "Missing 10-step observations")
    return all_rows


def updates(work, kind, group, step):
    folder = work / "traces" / ("branch" if kind == "branch" else ".") / "weights" / group / str(step)
    a = read(folder / "stage.json")
    require(
        a["step"] == step
        and a["group"] == group
        and [r["step"] for r in a["updates"]] == list(range(step - 9, step + 1)),
        "Update gap",
    )
    return a


def diagnostic(work, group, rows, kind, values, bands):
    stats = []
    for r in rows:
        step = r["step"]
        mode = "archive" if kind == "branch" and step == 600 else kind
        m = values[mode, step]
        require(
            r["weight"] == m["weight"] and abs(m["mse"] - np.mean(m["loss"])) < 1e-10,
            "Mismatch in post-hoc MSE",
        )
        raw = layer_grid(r["layers"])
        levels = collapse(raw, bands)
        if "bands" in r:
            require(levels == r["bands"], "Changed band assignment")
        u = []
        if mode != "archive":
            info = updates(work, mode, group, step)
            require(info["sha"] == r["weight"], "Weights do not match activations")
            u = info["updates"]
        changes = r.get("changes") if mode != "archive" else None
        stats.append(
            dict(
                group=group,
                kind=kind,
                step=step,
                weight=r["weight"],
                loss=m["mse"],
                head=r["lar"],
                clean=r["clean_rank"],
                rank=mean(v["rank"] for v in r["layers"]),
                cos=changes["pooled"] if changes else None,
                high=mean(changes["cos"][:2]) if changes else None,
                low=mean(changes["cos"][2:]) if changes else None,
                train_loss=mean(e["loss"] for e in u) if u else None,
                grad=max(e["grad"] for e in u) if u else None,
                sigma=mean(s for e in u for s in e["times"]) if u else None,
                **levels,
            )
        )
    with_derivatives(stats, [*levels, "head", "rank", "clean"])
    return stats


def collect_features(work, previous, plan):
    features = []
    evidence = {}
    for idx, case in enumerate(plan["cases"]):
        g = case["group"]
        original = read(previous / "probes" / (g.replace("/", "-") + ".json"))
        require(
            original["group"] == g
            and digest(previous / "probes" / (g.replace("/", "-") + ".json"))
            == read(previous / "sealed/lock.json")["probes"][g],
            "Old probes changed",
        )
        replay = trace(work, g)
        held = read(work / "heldout" / f"{idx}.json")
        require(held["group"] == g and len(held["results"]) == 112, "Validation coverage")
        values = {(m["kind"], m["step"]): m for m in held["results"]}
        restart = held["diagnostics"]
        require([r["step"] for r in restart] == list(range(600, 701, 10)), "Restart coverage")
        anchors = {r["step"]: r for r in original["rows"] if r["step"] in (600, 700)}
        for step in anchors:
            require(
                case["sha"][str(step)] == values["archive", step]["weight"] == anchors[step]["weight"],
                "Anchor mismatch",
            )
        diff = float(np.max(abs(layer_grid(anchors[600]["layers"]) - layer_grid(restart[0]["layers"]))))
        require(diff < 1e-6, "Anchor replay error")
        for kind, rows in [("replay", replay[1:]), ("branch", restart)]:
            features.extend(diagnostic(work, g, rows, kind, values, plan["block_bands"]))
        original_losses = read(work / "checks/history.json")[g]
        errors = {}
        for s in range(610, 701, 10):
            first = updates(work, "replay", g, s)["updates"]
            second = updates(work, "branch", g, s)["updates"]
            require(
                all(
                    x["indices"] == y["indices"] and x["times"] == y["times"]
                    for x, y in zip(first, second)
                ),
                "Sampler drift",
            )
            for row in second:
                errors[row["step"]] = row["loss"] - original_losses[str(row["step"])]
        require(errors[601] == 0, "First update differs from archived history")
        r = read(work / "traces/branch/training" / g / "restore.json")
        require(
            r["files"]["pytorch_lora_weights.safetensors"] == case["sha"]["600"]
            and r["files"]["optimizer.bin"] == read(work / "checks/resume.json")[g]["optimizer"],
            "Optimizer mismatch",
        )
        evidence[g] = dict(
            first_error=errors[601],
            second_error=errors[602],
            max_lar_error=diff,
            restore=r,
            reference={str(s): values["archive", s]["mse"] for s in anchors},
            matches=read(work / "traces/training" / g / "complete.json")["matches"],
            restart700=read(work / "traces/branch/training" / g / "anchors.json")["700"],
        )
    return features, evidence


def records(work, group, mode):
    result = {}
    for k in select_steps(mode):
        file = work / "stats" / mode / group / (k + ".json")
        m = read(file)
        h = m["summary"]
        src = work / "render" / mode / group / k / "result.json"
        require(
            (h["mode"], h["key"], h["group"], h["sha"]) == (mode, k, group, digest(src)),
            "Mislinked evaluation",
        )
        require(
            [v["seed"] for v in m["rows"]] == list(range(h["seed"], h["seed"] + h["n"])), "Changed draws"
        )
        result[k] = m
    return result


def comparisons(group, mode, stages):
    pairs = []
    selections = [("600", k) for k in stages if k != "600"]
    if mode in ("main", "check", "branch"):
        sequence = FOCUS if mode != "branch" else range(600, 701, 10)
        selections.extend((str(s - 10), str(s)) for s in sequence[1:] if s != 610)
    for a, b in selections:
        x, y = stages[a], stages[b]
        tests = paired(x["rows"], y["rows"], "match")
        for metric in ("shape64", "size_only"):
            tests.update({metric + "_" + k: v for k, v in paired(x["rows"], y["rows"], metric).items()})
        pairs.append(
            dict(
                group=group,
                mode=mode,
                base=a,
                to=b,
                quality_delta=y["summary"]["quality"] - x["summary"]["quality"],
                **tests,
            )
        )
    return pairs


def associations(stages, features, g, mode):
    branch = mode == "branch"
    steps = list(range(600, 701, 10)) if branch else FOCUS
    points = [
        r
        for r in features
        if r["group"] == g and r["kind"] == ("branch" if branch else "replay") and r["step"] in steps
    ]
    require([x["step"] for x in points] == list(steps), "Wrong association interval")
    output = []
    for signal in [
        "total",
        "early",
        "mid",
        "late",
        "total_v",
        "early_v",
        "mid_v",
        "late_v",
        "mid_o",
        "late_o",
        "total_q",
        "total_k",
        "total_o",
    ]:
        for metric in ("quality", "shape", "shape64", "size_only", "area_p50", "near_rate", "margin"):
            for prefix in ("", "v_", "a_"):
                pairs = [
                    (r[prefix + signal], stages[str(r["step"])]["summary"][metric])
                    for r in points
                    if r[prefix + signal] is not None
                ]
                x, y = zip(*pairs)
                output.append(
                    dict(
                        group=g,
                        mode=mode,
                        feature=prefix + signal,
                        metric=metric,
                        n=len(x) - 1,
                        **lead(x, y),
                    )
                )
    return output


MODES = ("main", "check", "branch", "swap", "swap_main")


def planned(plan):
    counts = [len(select_steps(mode)) for mode in MODES]
    total = sum(
        count * plan["n"][int(mode not in ("main", "swap_main"))] for mode, count in zip(MODES, counts)
    )
    return tuple(len(plan["cases"]) * v for v in (sum(counts), total))


def combine(work, previous, output):
    plan = read(work / "plan.json")
    features, evidence = collect_features(work, previous, plan)
    scores = []
    effects = []
    relations = []
    for case in plan["cases"]:
        g = case["group"]
        for mode in MODES:
            items = records(work, g, mode)
            scores.extend(s["summary"] for s in items.values())
            effects.extend(comparisons(g, mode, items))
            if mode in ("main", "check", "branch"):
                relations.extend(associations(items, features, g, mode))
    require(
        (len(scores), sum(r["n"] for r in scores)) == planned(plan)
        and len(features) == len(plan["cases"]) * (len(STEPS) + 11),
        "Missing experiment outputs",
    )
    with staged_dir(output) as tmp:
        write_csv(tmp / "features.csv", features)
        write_csv(tmp / "scores.csv", scores)
        write_csv(tmp / "paired.csv", effects)
        write_csv(tmp / "lead.csv", relations)
        atomic_json(tmp / "replay.json", evidence)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("work", "previous", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    combine(a.work, a.previous, a.out)
