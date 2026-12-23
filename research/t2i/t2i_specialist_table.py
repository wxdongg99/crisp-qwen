"""Audit restricted training and join specialist outcomes to frozen matched A/B/C controls."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
from crisp_qwen.core.io import read, write_csv, require, atomic_json
from crisp_qwen.core.hashing import digest, hash_bytes
from research.t2i.t2i_specialists import ARMS, SEED, WEIGHTS
from research.t2i.t2i_resume import fingerprint
from research.t2i.train_t2i_mask import SOURCE_SHA
from research.t2i.t2i_validation import references
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_specialist_loss import METHODS, collect
from research.t2i.t2i_specialist_score import masks, check_batch
from research.t2i.t2i_split_table import METRICS, summarize, read_rows, overall, difference_rows
from research.t2i.t2i_split_checks import topology
from research.t2i.t2i_split_score import reference, gallery, names, read_code, unpack
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_split_render import SEEDS
from research.t2i.t2i_split_fresh import compare

CONTRASTS = ("E-A", "E-C", "E-B", "H-A", "H-C", "H-B", "H-E")
FIELDS = (
    *METRICS,
    "components",
    "tiny",
    "outside_largest",
    "gap_components",
    "gap_tiny",
    "gap_outside_largest",
)


def training(root, tasks, out):
    rows = []
    log = []
    for task in tasks:
        i = task["index"]
        tracks = {}
        for k, (lo, hi, begin, end) in ARMS.items():
            folder = root / "weights" / f"{i}-{k}"
            rec = read(folder / "complete.json")
            info = read(folder / "launch.json")
            ident = fingerprint([k, ARMS[k], task, SOURCE_SHA, SEED])
            require(
                rec["identity"] == info["identity"] == ident
                and rec["index"] == i == info["task"]
                and rec["arm"] == info["arm"] == k
                and rec["group"] == task["group"] == info["group"]
                and info["trainer"] == SOURCE_SHA
                and rec["weight"] == digest(folder / WEIGHTS)
                and rec["seed"] == SEED
                and rec["trace"] == digest(folder / "updates.json"),
                "Checkpoint identity",
            )
            if k == "E":
                parent = read(folder / "restored.json")
                require(
                    parent["step"] == 300
                    and parent["state"]["optimizer.bin"] == task["optimizer"]
                    and parent["state"][WEIGHTS] == rec["parent"] == task["weight"],
                    "Unverified parent",
                )
            else:
                require(
                    rec["parent"] is None and "--resume_from_checkpoint" not in info["argv"],
                    "H must start fresh",
                )
            trace = read(folder / "updates.json")
            tracks[k] = trace
            ts = np.array([v["t"] for v in trace])
            ids = np.array([v["indices"] for v in trace])
            loss = np.array([v["mse"] for v in trace])
            require(
                [v["step"] for v in trace] == list(range(begin + 1, end + 1))
                and len(trace) == rec["steps"]
                and ids.shape == ts.shape == (end - begin, 4)
                and ts.min() >= lo
                and ts.max() <= hi
                and np.isfinite(loss).all()
                and ids.min() >= 0
                and ids.max() < len(task["files"]) - 1,
                "Training steps or mask indices",
            )
            rows.append(
                dict(
                    group=task["group"],
                    arm=k,
                    begin=begin,
                    end=end,
                    updates=len(trace),
                    seed=SEED,
                    device=rec["device"],
                    min_t=ts.min(),
                    max_t=ts.max(),
                    draws=ts.size,
                    mean_t=ts.mean(),
                    peak_mib=rec["peak_mib"],
                    weight=rec["weight"],
                    optimizer=rec["optimizer"],
                    parent=rec["parent"],
                    trace=rec["trace"],
                )
            )
            for j in range(0, len(trace), 50):
                log.append(
                    dict(group=task["group"], arm=k, step=begin + j + 50, mse=loss[j : j + 50].mean())
                )
        require(
            all(a["indices"] == b["indices"] for a, b in zip(tracks["high"], tracks["low"])),
            "High/low data order differs",
        )
    require(len(rows) == len(set(r["weight"] for r in rows)) == 84, "Missing or duplicated adapters")
    write_csv(out / "training.csv", rows)
    write_csv(out / "curve.csv", log)


def panel(root, prior, job, mode, indices):
    old, _, _ = read_rows(prior, job, mode, read_code(prior))
    data = {k: old[k] if k in old else [] for k in METHODS}
    g = job["group"]
    hashes = []
    checks = {}
    for key in names(job, mode, SEEDS[mode][1]):
        meta = root / "results" / key / "full.json"
        hashes.append(check_batch(prior, root, indices[key]))
        score = root / "scores" / (key + ".json")
        packet = read(score)
        require(
            packet["inputs"] == hashes and all(x["group"] == g for x in packet["rows"]), "Invalid scores"
        )
        info = read(meta)
        require(info["code"] == digest(root / "research/t2i/t2i_specialist_render.py"), "Render version")
        require(
            set(info["trace"]) == {"initial", "A", "E_branch", "H_branch", "E", "H"}
            and all(
                len(set(vals)) == len(vals) == len(info["job"]["seeds"])
                for vals in info["trace"].values()
            ),
            "Incomplete or duplicate sampling traces",
        )
        checks[key] = dict(
            run=digest(meta), scores=digest(score), device=info["device"], verified=info["verified"]
        )
        for v in packet["rows"]:
            data[v["arm"]].append(v)
    first, n = SEEDS[mode]
    for k, series in data.items():
        require(
            [v["seed"] for v in series] == list(range(first, first + n)), f"Unpaired seeds {g}/{mode}/{k}"
        )
        images = np.concatenate([masks(prior, root, key)[k] for key in checks])
        require(
            all(r["pixels"] == hash_bytes(img) for r, img in zip(series, images)), "Broken pixel join"
        )
    return data, checks


def connectivity(measures, arm, truth):
    x = np.array([v["topology"][arm] for v in measures if arm in v["topology"]])
    res = {}
    for j, k in enumerate(("components", "tiny", "outside_largest")):
        res[k] = x[:, j].mean()
        res["gap_" + k] = wasserstein_distance(x[:, j], truth[:, j])
    return res


def effects(mode, group, rows):
    both = [x["effects"] for x in rows if x["effects"]]
    require(both, "No jointly valid masks")
    for key in both[0]:
        d = {k: np.mean([x[key][k] for x in both]) for k in both[0][key]}
        for c in (8, 16, 32):
            lo, hi = d["low" + str(c)], d["high" + str(c)]
            d[f"share{c}"] = lo / (lo + hi) if lo + hi else 0.0
        yield dict(panel=mode, group=group, comparison=key, n=len(both), **d)


def pairs(rows):
    for mode in SEEDS:
        v = {(s["group"], s["arm"]): s for s in rows if s["panel"] == mode}
        groups = sorted(set(g for g, k in v))
        for key in CONTRASTS:
            a, b = key.split("-")
            delta = {g: {k: v[g, a][k] - v[g, b][k] for k in FIELDS} for g in groups}
            for r in difference_rows(delta):
                yield dict(panel=mode, comparison=key, **r)


def displacement(c25, h25, c40, h40):
    """Predict clean masks at step 25 and compare with final masks in the same native frame."""
    images = (c25, h25, c40, h40)
    if not all(valid(m) for m in images):
        return None
    p, q, x, y = (np.argwhere(m).mean(0) for m in images)
    norm = np.linalg.norm

    def iou(a, b):
        return (a & b).sum() / (a | b).sum()

    return dict(
        pre_px=norm(p - q),
        final_px=norm(x - y),
        residual_px=norm((x - y) - (p - q)),
        c_move=norm(x - p),
        h_move=norm(y - q),
        pre_iou=iou(c25, h25),
        final_iou=iou(c40, h40),
        c_iou=iou(c25, c40),
        h_iou=iou(h25, h40),
    )


def trajectory(root, prior, checks):
    values = []
    for key in checks:
        a = unpack(prior / "results" / key)[4]
        m = masks(prior, root, key)
        for fields in zip(a, m["preview"], m["C"], m["H"]):
            d = displacement(*fields)
            if d is not None:
                values.append(d)
    require(values, "No valid preview pairs")
    return dict(n=len(values), **{k: np.mean([r[k] for r in values]) for k in values[0]})


def joint(rows, screened):
    """Pair both metrics on the same defect. Empty screened subsets stay missing, never zero."""
    data = {(s["panel"], s["group"], s["arm"]): s for s in rows}
    for key in CONTRASTS:
        a, b = key.split("-")
        matched = {}
        for mode in SEEDS:
            subset = [s for s in screened if s["panel"] == mode and s["comparison"] == key]
            groups = {s["group"] for s in subset}
            require(len(groups) == len(subset) == 28, "Missing screened groups")
            wins = set()
            for g in groups:
                x, y = data[mode, g, a], data[mode, g, b]
                if x["held_iou"] > y["held_iou"] and x["gap_fine"] < y["gap_fine"]:
                    wins.add(g)
            keep = [s for s in subset if s["n"]]
            require(keep, "No screened pairs")
            matched[mode] = (wins, keep)
        common = set.intersection(*(s[0] for s in matched.values()))
        for mode, (wins, keep) in matched.items():
            yield dict(
                panel=mode,
                comparison=key,
                both=len(wins),
                both_panels=len(common),
                loss_up_despite_both=sum(
                    data[mode, g, a]["loss"] > data[mode, g, b]["loss"] for g in wins
                ),
                filtered_pairs=sum(s["n"] for s in keep),
                filtered_groups=len(keep),
                filtered_both=sum(s["both"] for s in keep),
                **{k: np.mean([s[k] for s in keep]) for k in ("delta_iou", "delta_match", "delta_fine")},
            )


def generate(root, prior, sweep, transfer, out):
    frozen = {(r["panel"], r["group"], r["arm"]): r for r in csv_rows(prior / "report/stages.csv")}
    losses = {(r["group"], r["arm"]): float(r["loss"]) for r in csv_rows(out / "validation.csv")}
    jobs = read(prior / "inputs/plan.json")
    plan = read(root / "conditions/jobs.json")
    indices = {item["key"]: item for item in plan["jobs"]}
    old = read(prior / "report/audit.json")
    require(
        len(plan["jobs"]) == len(indices) and plan["times"] == old["times"],
        "Wrong schedule or duplicate batches",
    )
    for key, j in indices.items():
        rec = old["batches"][key]
        require(
            rec["scores"] == digest(prior / f"scores/{key}.json")
            and rec["run"] == digest(prior / f"results/{key}/run.json")
            and j["initial"] == [old["initial"][str(seed)] for seed in j["seeds"]],
            "Changed reference scores or seeds",
        )
    rows = []
    interventions = []
    trajectories = []
    screened = []
    audit = {}
    for job in jobs:
        g = job["group"]
        ref = reference(job, sweep, transfer)
        _, _, truth = gallery(*ref)
        _, raw, held = references(ref[0])
        target = np.array([topology(raw[i]) for i in held[g]])
        for mode in SEEDS:
            data, checks = panel(root, prior, job, mode, indices)
            audit.update(checks)
            trajectories.append(dict(panel=mode, group=g, **trajectory(root, prior, checks)))
            for k, series in data.items():
                summary = summarize(series, truth[g])
                if k in "ABC":
                    old = frozen[mode, g, k]
                    require(
                        all(
                            abs(float(old[field]) - summary[field]) < 1e-10
                            for field in METRICS
                            if field != "loss"
                        ),
                        "Archived metrics changed",
                    )
                rows.append(
                    dict(
                        panel=mode,
                        group=g,
                        arm=k,
                        loss=losses[g, k],
                        **summary,
                        **connectivity(data["E"], k, target),
                    )
                )
            interventions.extend(effects(mode, g, data["E"]))
            for diff in CONTRASTS:
                a, b = diff.split("-")
                screened.append(
                    dict(
                        panel=mode, group=g, comparison=diff, **compare(data[b], data[a], truth[g], True)
                    )
                )
    require(len(rows) == 280 and len(audit) == 168 and set(audit) == set(indices), "Missing panels")
    write_csv(out / "contrasts.csv", list(pairs(rows)))
    atomic_json(out / "batches.json", audit)
    write_csv(out / "stages.csv", rows)
    write_csv(out / "arms.csv", list(overall(rows, "arm", FIELDS)))
    write_csv(out / "interventions.csv", interventions)
    write_csv(out / "changes.csv", list(overall(interventions, "comparison", list(interventions[0])[4:])))
    write_csv(out / "screened.csv", screened)
    write_csv(out / "joint.csv", list(joint(rows, screened)))
    write_csv(out / "preview.csv", trajectories)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "sweep", "transfer", "phase", "loss", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    training(a.root, read(a.root / "plan/tasks.json"), a.out)
    collect(a.phase, a.loss, a.prior, a.root, a.out)
    generate(a.root, a.prior, a.sweep, a.transfer, a.out)
