"""Separate same-run intervention evidence from hardware and prompt drift in the prior archive."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require, write_csv
from research.t2i.t2i_split_render import ARMS, SEEDS
from research.t2i.t2i_split_score import unpack, names
from research.t2i.t2i_templates import mask
from research.t2i.t2i_loss_panel import csv_rows


def historical(root, sweep, transfer):
    for job in read(root / "inputs/plan.json"):
        g = job["group"]
        src = sweep if job["kind"] == "sweep" else transfer
        idx = read(src / "protocol.json")["labels"].index(g)
        chunks = [root / "results" / key for key in names(job, "main", 64)]
        if not all((f / "run.json").exists() for f in chunks):
            continue
        device = read(chunks[0] / "run.json")["device"]
        pair = np.concatenate([unpack(f)[:2] for f in chunks], axis=1)
        for arm, x in zip(("A", "B"), pair):
            k = ARMS[arm][0]
            source = src / "results" / f"main-{idx}-{k}"
            ref = read(source / "result.json")
            require(
                ref["groups"] == [g]
                and ref["weight"][g] == job["weights"][str(k)]
                and ref["count"] == len(x) == 64
                and (ref["steps"], ref["cfg"], ref["batch"], ref["seed"]) == (40, 1.0, 16, 17001),
                "Invalid historical control",
            )
            pixels = []
            for i, r in enumerate(ref["rows"]):
                f = source / "mask" / g / f"{i:04d}.png"
                y = mask(f)
                require(
                    r["seed"] == 17001 + i
                    and r["mask_sha"] == digest(f)
                    and hash_bytes(y) == r["pixels"],
                    "Historical image changed",
                )
                pixels.append(y)
            y = np.stack(pixels)
            delta = (x ^ y).sum((1, 2))
            union = (x | y).sum((1, 2))
            yield dict(
                group=g,
                arm=arm,
                device=device,
                historical=ref["device"],
                count=len(x),
                exact=sum(delta == 0),
                pixel_delta=np.mean(delta) / 65536,
                mean_iou=np.mean(1 - delta / np.maximum(1, union)),
                area_pp=np.mean(abs(x.mean((1, 2)) - y.mean((1, 2)))) * 100,
            )


def paired(rows):
    by_key = {(r["panel"], r["group"], r["arm"]): r for r in rows}
    for g in sorted({r["group"] for r in rows}):
        for base in ("A", "B"):
            for panel in SEEDS:
                if (panel, g, base) not in by_key:
                    continue
                a = by_key[panel, g, base]
                c = by_key[panel, g, "C"]
                diffs = {
                    k: float(c[k]) - float(a[k])
                    for k in (
                        "loss",
                        "held",
                        "held_iou",
                        "ref_coverage",
                        "diversity",
                        "near_rate",
                        "area_p50",
                        "w1_pp",
                        "gap_fine",
                        "gap_rough",
                    )
                }
                yield dict(
                    group=g,
                    panel=panel,
                    base=base,
                    **diffs,
                    both=int(diffs["held_iou"] > 0 and diffs["gap_fine"] < 0),
                    both_match=int(diffs["held"] > 0 and diffs["gap_fine"] < 0),
                )


def topology(m):
    """Native 8-connected foreground. Track small isolated fragments separately."""
    from scipy.ndimage import label

    labels, _ = label(m, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel())[1:]
    return int((areas >= 3).sum()), int((areas < 3).sum()), float(1 - areas.max() / areas.sum())


def connectivity(root, sweep, transfer):
    from scipy.stats import wasserstein_distance
    from research.t2i.t2i_mask_render import valid
    from research.t2i.t2i_validation import references
    from research.t2i.t2i_split_score import reference
    from functools import lru_cache

    panel = lru_cache(maxsize=5)(references)
    for task in read(root / "inputs/plan.json"):
        g = task["group"]
        _, masks, ids = panel(reference(task, sweep, transfer)[0])
        ref = np.array([topology(masks[i]) for i in ids[g]])
        for mode, (_, n) in SEEDS.items():
            outputs = np.concatenate(
                [unpack(root / "results" / k)[:4] for k in names(task, mode, n)], axis=1
            )
            for arm, batch in zip(ARMS, outputs):
                x = np.array([topology(m) for m in batch if valid(m)])
                r = dict(group=g, panel=mode, arm=arm, n=len(x))
                for j, key in enumerate(("components", "tiny", "outside_largest")):
                    r[key] = x[:, j].mean()
                    r["real_" + key] = ref[:, j].mean()
                    r["gap_" + key] = wasserstein_distance(x[:, j], ref[:, j])
                yield r


def run(root, sweep, transfer, out):
    write_csv(out / "connectivity.csv", list(connectivity(root, sweep, transfer)))
    write_csv(out / "archive.csv", list(historical(root, sweep, transfer)))
    write_csv(out / "candidate.csv", list(paired(csv_rows(out / "stages.csv"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sweep", "transfer", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
