"""Score fixed draws while keeping full reruns, restarts and historical switches separate."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from research.t2i.t2i_dense_render import select_steps
from research.t2i.t2i_lar_score import panel
from research.t2i.t2i_selection import quality
from research.t2i.t2i_transfer import generation_score
from crisp_qwen.core.io import require, read, atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import FIX_SHA


def identity(mode, key):
    require(key in select_steps(mode), "Unplanned stage")
    if mode in ("swap", "swap_main"):
        return ("archive", int(key)) if key in ("600", "700") else ("switch", None)
    if mode == "branch":
        return (
            ("archive", 600)
            if key == "600"
            else ("archive", 700)
            if key == "old700"
            else ("branch", int(key))
        )
    return "replay", int(key)


def morphology(mask):
    """Principal axis ratio, with within-pixel variance for thin objects."""
    coords = np.transpose(np.nonzero(mask)).astype(float)
    if len(coords) == 0:
        return 0.0
    coords -= coords.mean(0)
    ev = np.linalg.eigvalsh(coords.T @ coords / len(coords)) + 1 / 12
    return float(np.sqrt(ev[1] / ev[0]))


def verify_record(work, case, mode, key, info):
    label = case["group"]
    kind, step = identity(mode, key)
    p = read(work / "plan.json")
    i = int(mode not in ("main", "swap_main"))
    require(
        (info["mode"], info["group"], info["key"], info["plan"])
        == (mode, label, key, digest(work / "plan.json")),
        "Wrong panel",
    )
    require(
        (
            info["size"],
            info["seed"],
            info["steps"],
            info["cfg"],
            info["count"],
            info["batch"],
            info["vae"]["weights_sha"],
        )
        == (256, p["seeds"][i], 40, 1.0, p["n"][i], 16, FIX_SHA),
        "Sampler changed",
    )
    require(
        info["device"]
        == ("NVIDIA L20X" if mode in ("main", "swap_main", "branch") else "NVIDIA GeForce RTX 4090"),
        "Hardware changed",
    )
    if mode in ("swap", "swap_main"):
        require(
            info["model"]["anchors"] == [case["sha"][s] for s in ("600", "700")], "Wrong original pair"
        )
    else:
        if kind == "archive":
            expected = case["sha"][str(step)]
        else:
            parent = work / "traces" / ("branch" if kind == "branch" else ".")
            expected = read(parent / "weights" / label / str(step) / "stage.json")["sha"]
        require(info["model"]["sha"] == expected, "Trace and generated slot disagree")
    require(
        len(info["rows"]) == info["count"]
        and all(
            r["group"] == label and r["index"] == j and r["seed"] == info["seed"] + j
            for j, r in enumerate(info["rows"])
        ),
        "Unpaired seeds",
    )
    return kind, step


def standard_shape(mask, side=None):
    """Drop absolute size for an auxiliary nearest-template test. Retain the outside aspect ratio."""
    side = max(mask.shape) if side is None else side
    require(side > 0, "Expected a positive shape resolution")
    y, x = np.nonzero(mask)
    require(len(x) > 0, "Empty shape")
    crop = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    size = tuple(max(1, round(n * side / max(crop.shape))) for n in reversed(crop.shape))
    return np.asarray(Image.fromarray(crop.astype("uint8")).resize(size, Image.Resampling.NEAREST)) > 0


def closest_size(area, group, areas):
    similarity = {g: max(min(v, area) / max(v, area) for v in vals) for g, vals in areas.items()}
    best = max(similarity.values())
    return float(similarity[group] == best) / sum(s == best for s in similarity.values())


def normalized_match(mask, group, normalized, side=None):
    from research.t2i.t2i_masks import crop, best_iou

    shape = standard_shape(mask, side)
    if not shape.any():
        return 0.0
    query = (int(shape.sum()), crop(shape))
    scores = {}
    for label, refs in normalized.items():
        best = 0.0
        for item in refs:
            best = best_iou(query, item, best)
        scores[label] = best
    peak = max(scores.values())
    return float(scores[group] == peak) / sum(s == peak for s in scores.values())


def score(job):
    from research.t2i.t2i_masks import inspect, crop, best_iou, symmetries

    work, folder, case, mode, key = job
    g = case["group"]
    path = work / "render" / mode / g / key
    info = read(path / "result.json")
    kind, step = verify_record(work, case, mode, key, info)
    ref, ids, bank, exact = panel(folder)
    require(digest(folder / "manifest.json") == case["panel"], "Different training panel")
    areas = {}
    sizes = (
        (32, 64, 96, info["size"])
        if mode in ("swap", "swap_main") and key in ("600", "700")
        else (64, info["size"])
    )
    normalized = {side: {} for side in sizes}
    for label, refs in bank.items():
        if label.split("/")[0] != g.split("/")[0]:
            continue
        areas[label] = [n for n, _ in refs]
        for side in sizes:
            shapes = [standard_shape(v[0], side) for _, v in refs]
            normalized[side][label] = [(int(m.sum()), symmetries(m)) for m in shapes if m.any()]
            require(normalized[side][label], "No normalized support")
    out = []
    for i, item in enumerate(info["rows"]):
        row = inspect(path, ref, bank, g, i, item, exact)
        with Image.open(path / "mask" / g / f"{i:04d}.png") as im:
            mask = np.asarray(im) > 0
        ids_best = []
        other = 0.0
        winners = []
        if row["usable"]:
            query = (int(mask.sum()), crop(mask))
            scores = {
                c: [best_iou(query, r) for r in refs]
                for c, refs in bank.items()
                if c.split("/")[0] == g.split("/")[0]
            }
            best = max(max(x) for x in scores.values())
            winners = [c.split("/")[1] for c, v in scores.items() if max(v) == best]
            own = max(scores[g])
            other = max(max(v) for c, v in scores.items() if c != g)
            ids_best = [i for i, v in enumerate(scores[g]) if v == own]
            require(
                own == row["closest_iou"]
                and row["match"] == int(g.split("/")[1] in winners) / len(winners),
                "Metric drift",
            )
        row.update(
            orientation_ratio=morphology(mask),
            nearest=ids_best,
            other=other,
            winners=winners,
            **{
                f"shape{side}": normalized_match(mask, g, normalized[side], side)
                if row["usable"]
                else 0.0
                for side in sizes
            },
            size_only=closest_size(int(mask.sum()), g, areas) if row["usable"] else 0.0,
        )
        out.append(row)
    q = quality(out, [100 * ref[i].mean() for i in ids[g]])
    good = [t for t in out if t["usable"]]
    require(good, "No usable images")
    record = dict(
        group=g,
        mode=mode,
        key=key,
        kind=kind,
        step=step,
        seed=info["seed"],
        device=info["device"],
        sha=digest(path / "result.json"),
        quality=generation_score(q),
        **{
            f"shape{side}": float(np.mean([r[f"shape{side}"] for r in out])) if side in sizes else None
            for side in (32, 64, 96, info["size"])
        },
        size_only=float(np.mean([r["size_only"] for r in out])),
        near_rate=q["near"] / q["n"],
        elongation=float(np.median([r["orientation_ratio"] for r in good])),
        mean_iou=float(np.mean([r["closest_iou"] for r in good])),
        margin=float(np.mean([r["closest_iou"] - r["other"] for r in good])),
        **q,
    )
    dest = work / "stats" / mode / g / (key + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(dest, dict(summary=record, rows=out))
    return mode, g, key


def run(a):
    plan = read(a.work / "plan.json")
    todo = []
    for case in plan["cases"]:
        g = case["group"]
        folder = a.sweep / "inputs/panel" if case["prior"] else a.transfer / "panels" / g.split("/")[0]
        for mode in ("main", "check", "branch", "swap", "swap_main"):
            for s in select_steps(mode):
                record = a.work / "render" / mode / g / s / "result.json"
                if a.available and not record.exists():
                    continue
                if a.available and (a.work / "stats" / mode / g / (s + ".json")).exists():
                    continue
                todo.append((a.work, folder, case, mode, s))
    if todo:
        with Pool(a.workers) as pool:
            for row in pool.imap_unordered(score, todo):
                print(*row, flush=True)
    print("DONE", len(todo), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "sweep", "transfer"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--available", action="store_true")
    run(p.parse_args())
