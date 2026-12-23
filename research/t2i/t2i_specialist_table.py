"""Audit restricted training and join specialist outcomes to frozen matched A/B/C controls."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
from crisp_qwen.core.io import read, write_csv, require, atomic_json
from crisp_qwen.core.hashing import digest, hash_bytes
from research.t2i.t2i_specialists import ARMS, SEED, WEIGHTS, EH, FG, CUTS
from research.t2i.t2i_resume import fingerprint
from research.t2i.train_t2i_mask import SOURCE_SHA
from research.t2i.t2i_validation import references
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_specialist_loss import collect
from research.t2i.t2i_specialist_score import masks, check_batch
from research.t2i.t2i_split_table import METRICS, summarize, read_rows, overall, difference_rows
from research.t2i.t2i_split_checks import topology
from research.t2i.t2i_split_score import reference, gallery, names, read_code, unpack
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_split_render import SEEDS
from research.t2i.t2i_split_fresh import compare

CONTRASTS = ("E-A", "E-C", "E-B", "H-A", "H-C", "H-B", "H-E")
FG_CONTRASTS = tuple(f"{a}-{b}" for a in FG for b in "ABCEH") + ("G-F",)
FIELDS = (
    *METRICS,
    "components",
    "tiny",
    "outside_largest",
    "gap_components",
    "gap_tiny",
    "gap_outside_largest",
)


def matched_draws(tracks):
    """Check equal indices and whether the logged discrete times allow a common uniform draw."""
    lower, upper = 0.0, 1.0
    for k, cut in CUTS.items():
        require(
            [r["indices"] for r in tracks[k]] == [r["indices"] for r in tracks["E"]],
            "Continuation order changed",
        )
        t = np.asarray([r["t"] for r in tracks[k]])
        n = cut - 1
        lower = np.maximum(lower, (n - t) / n)
        upper = np.minimum(upper, (n - t + 1) / n)
    require(np.all(lower < upper), "Unpaired time draws")


def training(root, tasks, out, eh=None):
    rows = []
    log = []
    for task in tasks:
        i = task["index"]
        tracks = {}
        parents = {}
        for k in (*EH, *FG) if eh else EH:
            lo, hi, begin, end = ARMS[k]
            source = (eh or root) if k in EH else root
            folder = source / "weights" / f"{i}-{k}"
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
            if begin:
                parent = read(folder / "restored.json")
                parents[k] = parent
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
        if eh:
            require(parents["E"] == parents["F"] == parents["G"], "Mismatched optimizer, RNG or schedule")
            matched_draws(tracks)
    expected = 28 * (len(EH) + (len(FG) if eh else 0))
    require(
        len(rows) == len(set(r["weight"] for r in rows)) == expected, "Missing or duplicated adapters"
    )
    write_csv(out / "training.csv", rows)
    write_csv(out / "curve.csv", log)


def panel(root, prior, job, mode, indices, methods="EH"):
    old, _, _ = read_rows(prior, job, mode, read_code(prior))
    data = {k: old[k] if k in old else [] for k in "ABC" + methods}
    g = job["group"]
    hashes = []
    checks = {}
    for key in names(job, mode, SEEDS[mode][1]):
        meta = root / "results" / key / "full.json"
        hashes.append(check_batch(prior, root, indices[key], methods))
        score = root / "scores" / (key + ".json")
        packet = read(score)
        require(
            packet["inputs"] == hashes and all(x["group"] == g for x in packet["rows"]), "Invalid scores"
        )
        info = read(meta)
        require(info["code"] == digest(root / "research/t2i/t2i_specialist_render.py"), "Render version")
        require(
            set(info["trace"]) == {"initial", "A", *methods, *(k + "_branch" for k in methods)}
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
        images = np.concatenate([masks(prior, root, key, methods)[k] for key in checks])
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


def pairs(rows, contrasts=CONTRASTS):
    for mode in SEEDS:
        v = {(s["group"], s["arm"]): s for s in rows if s["panel"] == mode}
        groups = sorted(set(g for g, k in v))
        for key in contrasts:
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


def joint(rows, screened, contrasts=CONTRASTS):
    """Pair both metrics on the same defect. Empty screened subsets stay missing, never zero."""
    data = {(s["panel"], s["group"], s["arm"]): s for s in rows}
    for key in contrasts:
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


def probe_summary(root, eh, phase, loss, out):
    """Keep midpoint diagnostics separate from model selection and every primary cell."""
    from research.t2i.t2i_specialist_loss import (
        references as validation_sources,
        prior,
        check_probe,
        PROBE,
        PROBE_ROUTES,
    )
    from research.t2i.t2i_loss_draws import SEEDS as noise_seeds

    require(eh is not None, "The probe requires the E/H reference")
    sources, hashes = validation_sources(phase, loss)
    rows = []
    for item in read(root / "plan/tasks.json"):
        i, g = item["index"], item["group"]
        rec = read(root / f"probe312/{i}.json")
        fg = read(root / f"metrics/{i}.json")
        previous = read(eh / f"metrics/{i}.json")
        a, b = prior(phase, loss, sources[g], hashes)
        expected = {
            **fg["weights"],
            "low": previous["weights"]["low"],
            "800": sources[g]["weights"]["800"],
        }
        require(
            rec["index"] == i
            and rec["group"] == g
            and rec["reference"] == hashes[g]
            and rec["seeds"] == list(noise_seeds)
            and rec["times"] == list(PROBE)
            and rec["vae"] == fg["vae"]
            and rec["weights"] == expected
            and rec["device"] == fg["device"]
            and set(rec["scores"]) == set(expected),
            "Unpaired probe",
        )
        values = {k: np.array(x) for k, x in rec["scores"].items()}
        for k, old in {"800": b, "low": previous["scores"]["low"], **fg["scores"]}.items():
            check_probe(values[k], np.array(old))
        cells = {k: x[..., PROBE.index(312)] for k, x in values.items()}
        require(
            np.array_equal(a, np.array(fg["scores"]["base"]))
            and all(np.isfinite(x).all() and (x > 0).all() for x in cells.values()),
            "Invalid probe",
        )
        rows.append(dict(group=g, **{k: cells[branch].mean() for k, branch in PROBE_ROUTES.items()}))
    write_csv(out / "probe312.csv", rows)


def generate(root, prior, sweep, transfer, out, eh=None):
    upstream = eh or prior
    frozen = {(r["panel"], r["group"], r["arm"]): r for r in csv_rows(upstream / "report/stages.csv")}
    contrasts = CONTRASTS + FG_CONTRASTS if eh else CONTRASTS
    original_batches = read(eh / "report/batches.json") if eh else {}
    measured = "F" if eh else "E"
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
            data, checks = panel(eh or root, prior, job, mode, indices)
            if eh:
                require(all(original_batches[k] == v for k, v in checks.items()), "E/H receipts changed")
                extra, checks = panel(root, prior, job, mode, indices, "FG")
                data.update({k: extra[k] for k in FG})
            else:
                trajectories.append(dict(panel=mode, group=g, **trajectory(root, prior, checks)))
            audit.update(checks)
            for k, series in sorted(data.items()):
                summary = summarize(series, truth[g])
                if k in ("ABCEH" if eh else "ABC"):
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
                        **connectivity(data["F" if k in FG else "E"], k, target),
                    )
                )
            interventions.extend(effects(mode, g, data[measured]))
            for diff in contrasts:
                a, b = diff.split("-")
                screened.append(
                    dict(
                        panel=mode, group=g, comparison=diff, **compare(data[b], data[a], truth[g], True)
                    )
                )
    require(
        len(rows) == (392 if eh else 280) and len(audit) == 168 and set(audit) == set(indices),
        "Missing panels",
    )
    write_csv(out / "contrasts.csv", list(pairs(rows, contrasts)))
    atomic_json(out / "batches.json", audit)
    write_csv(out / "stages.csv", rows)
    write_csv(out / "arms.csv", list(overall(rows, "arm", FIELDS)))
    write_csv(out / "interventions.csv", interventions)
    write_csv(out / "changes.csv", list(overall(interventions, "comparison", list(interventions[0])[4:])))
    write_csv(out / "screened.csv", screened)
    write_csv(out / "joint.csv", list(joint(rows, screened, contrasts)))
    if trajectories:
        write_csv(out / "preview.csv", trajectories)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "sweep", "transfer", "phase", "loss", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--eh", type=Path, help="Join a new F/G run to these verified E/H artifacts")
    p.add_argument("--with-probe", action="store_true", help="Audit separate t=312 observations")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    training(a.root, read(a.root / "plan/tasks.json"), a.out, a.eh)
    collect(a.phase, a.loss, a.prior, a.root, a.out, a.eh)
    generate(a.root, a.prior, a.sweep, a.transfer, a.out, a.eh)
    if a.with_probe:
        probe_summary(a.root, a.eh, a.phase, a.loss, a.out)
