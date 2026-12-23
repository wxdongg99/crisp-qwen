"""Only post-hoc scores. Keep selection regret separate from changes to the learned model."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, staged_dir, write_csv
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_isolate_rules import END, GAP, START, PRIMARY, count_prior
from research.t2i.t2i_isolate_seal import verify, jobs
from research.t2i.t2i_isolate_review import load_all, check
from research.t2i.t2i_stopping_audit import excess

GRID = range(START, END + 1, GAP)


def by_group(rows, keys):
    parts = defaultdict(list)
    for row in rows:
        parts[tuple(row[k] for k in keys)].append(row)
    return parts


def curves(rows):
    data = defaultdict(dict)
    for q in rows:
        item = data[int(q["seed"]), q["group"], q.get("variant", "raw")]
        t = int(q["step"])
        v = float(q["mse"])
        require(t not in item and np.isfinite(v) and v > 0, "Duplicate or invalid MSE")
        item[t] = v
    return data


def reduce_scores(values):
    x = np.asarray(values, float)
    return dict(
        n=len(x),
        mean_pct=x.mean(),
        median_pct=np.median(x),
        within2=int((x <= 2).sum()),
        within5=int((x <= 5).sum()),
        worst_pct=x.max(),
        negative=int((x < 0).sum()),
    )


def summaries(choices, keys):
    for names, items in by_group(choices, keys).items():
        for seed in (None, *sorted({v["seed"] for v in items})):
            a = [q for q in items if seed is None or seed == q["seed"]]
            yield dict(
                **dict(zip(keys, names)),
                seed=seed if seed is not None else "both",
                **reduce_scores([v["excess"] for v in a]),
                mean_step=np.mean([v["step"] for v in a]),
                mean_cost=np.mean([v["cost"] for v in a]),
                mse=np.mean([v["mse"] for v in a]),
                wins500=sum(v["vs500"] < -1e-8 for v in a),
                ref_mean_pct=np.mean([v["ref_pct"] for v in a]),
                vs_original_500_pct=np.mean([v["vs_original_500"] for v in a]),
                ref_within5=sum(v["ref_pct"] <= 5 for v in a),
                ref_negative=sum(v["ref_pct"] < 0 for v in a),
                hits=sum(v["alarm"] for v in a),
                **(
                    dict(
                        joint_mean_pct=np.mean([q["joint_pct"] for q in a]),
                        joint_within5=sum(q["joint_pct"] <= 5 for q in a),
                    )
                    if "joint_pct" in a[0]
                    else {}
                ),
            )


def previous(old):
    d = read(old / "report/score.json")
    require(
        d["seal"] == digest(old / "locked/lock.json")
        and d["files"]["loss.csv"] == digest(old / "report/loss.csv"),
        "Original comparison changed",
    )
    values = curves(csv_rows(old / "report/loss.csv"))
    require(
        len(values) == 8 and all(sorted(v) == list(GRID) for v in values.values()),
        "Wrong unaltered panel",
    )
    return values


def evaluate_isolation(root, old, rows):
    own = curves(rows)
    original = previous(old)
    require(own.keys() == original.keys(), "Changed cohorts")
    require(
        read(root / "review/input/index.json")["data"] == read(old / "review/input/index.json")["data"],
        "Reference masks or draws differ",
    )
    records = csv_rows(root / "locked/decisions.csv")
    hashes = {k: read(path / "weights.json") for k, path in [("original", old), ("isolated", root)]}
    choices = []
    for q in records:
        g, method = q["group"], q["method"]
        span, s, seed, i, cost = map(int, [q["span"], q["step"], q["seed"], q["index"], q["cost"]])
        isolated = q["arm"] != "original"
        w = hashes["isolated" if isolated else "original"][f"{seed}-{i}"]
        require(s in GRID and s <= cost <= END and w[str(s)] == q["sha"], "Misaligned isolation decision")
        ref = original[seed, g, "raw"]
        v = own[seed, g, "raw"] if isolated else ref
        best = min(GRID, key=v.get)
        block = min(range(START, END + 1, span), key=v.get)
        choices.append(
            dict(
                arm=q["arm"],
                seed=seed,
                group=g,
                span=span,
                templates=int(q["n"]),
                method=method,
                step=s,
                cost=cost,
                alarm=int(q["alarm"]),
                best=best,
                mse=v[s],
                minimum=v[best],
                excess=excess(v[s], v[best]),
                ref_pct=excess(v[s], min(ref.values())),
                vs500=100 * (v[s] - v[500]) / v[best],
                vs_original_500=excess(v[s], ref[500]),
                matched_step_pct=excess(v[s], ref[s]),
                best_endpoint=block,
                grid_penalty=excess(v[block], v[best]),
                endpoint_excess=excess(v[s], v[block]) if s % span == 0 else None,
            )
        )
    arms = by_group(choices, ("arm", "span", "seed", "group"))
    require(
        len(arms) == 16 and all(len(q) == len({u["method"] for u in q}) for q in arms.values()),
        "Missing counterfactual",
    )
    impacts = []
    for tag, seed, j in jobs(root):
        g = j["group"]
        v = own[seed, g, "raw"]
        base = original[seed, g, "raw"]
        span = int(records[0]["span"])
        ab = {k: {q["method"]: q for q in arms[k, span, seed, g]} for k in (str(span), "original")}
        others = ab["original"]
        alt = ab[str(span)]
        require(others.keys() == alt.keys(), "Incomplete decisions")
        impacts.append(
            dict(
                seed=seed,
                group=g,
                span=span,
                n=len(j["ids"]),
                best=min(v, key=v.get),
                original_best=min(base, key=base.get),
                best_change_pct=excess(min(v.values()), min(base.values())),
                at500_change_pct=excess(v[500], base[500]),
                at80_change_pct=alt["count80"]["matched_step_pct"],
                choice_change_pct=excess(alt[PRIMARY]["mse"], others[PRIMARY]["mse"]),
                vs_old_Q2=excess(alt[PRIMARY]["mse"], others["Q2"]["mse"]),
                vs_old_80=excess(alt[PRIMARY]["mse"], others["count80"]["mse"]),
                same_picker_80_step=count_prior(len(j["ids"])),
                early_mse_change_pct=excess(
                    np.mean([v[k] for k in GRID if k <= 500]),
                    np.mean([base[k] for k in GRID if k <= 500]),
                ),
            )
        )
    return choices, impacts


def ema_decisions(root, rows):
    values = curves(rows)
    table = read(root / "weights.json")
    out = []
    for q in csv_rows(root / "locked/decisions.csv"):
        seed, g, ver = int(q["seed"]), q["group"], q["variant"]
        raw = values[seed, g, "raw"]
        v = values[seed, g, ver]
        tag = f"{seed}-{q['index']}" + ("-ema" if ver == "ema" else "")
        require(table[tag][q["step"]] == q["sha"] and v.keys() == raw.keys(), "Misaligned EMA decision")
        for scope, where, d_self, d_ref in (
            ("fine", int(q["step"]), sorted(raw), sorted(raw)),
            ("expert", int(q["coarse"]), range(100, max(raw) + 1, 100), range(100, max(raw) + 1, 50)),
            ("previous", min(int(q["step"]), END), GRID, GRID),
        ):
            if scope == "expert" and q["method"] == "250":
                continue
            best = min(d_self, key=v.get)
            ref = min(d_ref, key=raw.get)
            joint = min(raw[ref], min(values[seed, g, "ema"][i] for i in d_self))
            out.append(
                dict(
                    seed=seed,
                    group=g,
                    scope=scope,
                    variant=ver,
                    method=q["method"],
                    step=where,
                    cost=where,
                    alarm=0,
                    nominal=int(q["step"]),
                    capped=int(where < int(q["step"]) and scope == "previous"),
                    best=best,
                    raw_best=ref,
                    minimum=v[best],
                    raw_min=raw[ref],
                    joint_min=joint,
                    joint_pct=excess(v[where], joint),
                    mse=v[where],
                    excess=excess(v[where], v[best]),
                    ref_pct=excess(v[where], raw[ref]),
                    floor_change_pct=excess(v[best], raw[ref]),
                    same_step_pct=excess(v[where], raw[where]),
                    vs500=100 * (v[where] - v[500]) / v[best],
                    vs_original_500=excess(v[where], raw[500]),
                )
            )
    return out


def run(root, old):
    seal = check(root)
    rows, hashes = load_all(root)
    arm = read(root / "locked/seal.json")["arm"]
    tables = dict(loss=rows)
    if arm == "ema":
        choices = ema_decisions(root, rows)
        keys = ["scope", "variant", "method"]
    else:
        choices, tables["paired"] = evaluate_isolation(root, old, rows)
        keys = ["span", "arm", "method"]
    tables.update(selected=choices, summary=list(summaries(choices, keys)))
    with staged_dir(root / "report") as out:
        for k, v in tables.items():
            write_csv(out / (k + ".csv"), v)
        atomic_json(out / "audit.json", hashes)
        require(seal == verify(root), "Changed decisions")
        atomic_json(
            out / "score.json", dict(seal=seal, files={p.name: digest(p) for p in sorted(out.iterdir())})
        )
    for q in tables["summary"]:
        if q["seed"] != "both" or q.get("arm", arm) != arm or q.get("scope", "fine") != "fine":
            continue
        print(
            arm,
            q.get("variant", ""),
            q["method"],
            round(q["mean_pct"], 3),
            q["within5"],
            q["n"],
            round(q["ref_mean_pct"], 3),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    run(**vars(p.parse_args()))
