"""All valid T2I mask pairs, retaining the seed axis for paired uncertainty estimates."""

import argparse
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from research.t2i.t2i_dense_score import normalized_match, standard_shape, verify_record
from research.t2i.t2i_dense_train import FOCUS
from research.t2i.t2i_dense_render import select_steps
from research.t2i.t2i_validation import references
from research.t2i.t2i_templates import mask
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest, hash_bytes

WINDOWS = {"main": FOCUS, "check": FOCUS, "branch": list(range(600, 701, 10))}


def distances(masks, side=None):
    """NaN marks a self-pair or an invalid draw. Identical valid shapes are distance zero."""
    from research.t2i.t2i_masks import best_iou, crop, symmetries

    mat = np.full((len(masks), len(masks)), np.nan)
    refs = []
    for i, m in enumerate(masks):
        if m is None:
            continue
        shape = standard_shape(m, side)
        if not shape.any():
            continue
        size = int(shape.sum())
        query = size, crop(shape)
        for j, r in refs:
            mat[i, j] = mat[j, i] = 1 - best_iou(query, r)
        refs.append((i, (size, symmetries(shape))))
    return mat


def summarize(mat):
    upper = mat[np.triu_indices(len(mat), 1)]
    good = upper[np.isfinite(upper)]
    require(len(good) > 0 and good.min() >= 0 and good.max() <= 1, "No usable mask pairs")
    return dict(
        pairs=len(good), diversity=float(good.mean()), near_pairs=float(np.mean(1 - good >= 0.80))
    )


def weighted_mean(mat, weights):
    """Bootstrap the mean over distinct valid seeds. Each unordered pair has weight wi*wj."""

    def sums(a):
        return np.einsum("bi,bi->b", weights @ a, weights)

    num = sums(np.nan_to_num(mat))
    den = sums(np.isfinite(mat).astype(float))
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


@lru_cache(maxsize=10)
def templates(panel, manifest, cat, side):
    from research.t2i.t2i_masks import symmetries

    require(digest(panel / "manifest.json") == manifest, "Mismatched support set")
    meta, raw, _ = references(panel)
    result = {}
    for key, group in meta["groups"].items():
        if key.split("/")[0] != cat:
            continue
        result[key] = []
        for index in group["support"]:
            require(meta["rows"][index]["role"] == "support", "Held-out template")
            a = standard_shape(raw[index], side)
            require(a.any(), "Training mask vanished")
            result[key].append((int(a.sum()), symmetries(a)))
    return result


def stage(job):
    root, case, mode, s, panel, requested = job
    g = case["group"]
    folder = root / "render" / mode / g / str(s)
    source = read(folder / "result.json")
    kind, _ = verify_record(root, case, mode, str(s), source)
    stats = read(root / "stats" / mode / g / f"{s}.json")
    q = stats["summary"]
    require(
        q["sha"] == digest(folder / "result.json") and len(stats["rows"]) == q["n"] == source["count"],
        "Broken result binding",
    )
    side = requested or source["size"]
    bank = templates(panel, case["panel"], g.split("/")[0], side)
    masks = []
    match = []
    for j, (r, a) in enumerate(zip(source["rows"], stats["rows"])):
        file = folder / "mask" / g / f"{j:04d}.png"
        x = mask(file)
        require(
            digest(file) == r["mask_sha"]
            and hash_bytes(x) == r["pixels"] == a["pixels"]
            and r["valid"] == a["usable"]
            and r["seed"] == a["seed"],
            "Changed mask or seed",
        )
        require(x.shape == (source["size"],) * 2, "Different output canvas")
        masks.append(x if r["valid"] else None)
        v = normalized_match(x, g, bank, side) if r["valid"] else 0.0
        if side == 64:
            require(v == a["shape64"], "Legacy template score differs")
        match.append(v)
    mat = distances(masks, side)
    summary = summarize(mat)
    n = int(np.isfinite(mat).any(axis=1).sum())
    require(q["valid"] == sum(r["valid"] for r in source["rows"]), "Validity drift")
    require(
        n * (n - 1) // 2 == summary["pairs"] and (requested or n == q["valid"]),
        "Incorrect denominator",
    )
    return (
        dict(
            group=g,
            mode=mode,
            step=s,
            kind=kind,
            weight=source["model"].get("sha") or case["sha"].get(str(s), q["sha"]),
            side=side,
            seed=source["seed"],
            count=q["n"],
            valid=q["valid"],
            normalized=n,
            match=float(np.mean(match)),
            raw=q["shape"],
            area=q["area_p50"],
            **summary,
        ),
        mat,
        np.array(match),
    )


def compute(root, out, workers, sweep, transfer, side=None):
    groups = read(root / "plan.json")["cases"]
    jobs = []
    for c in groups:
        panel = sweep / "inputs/panel" if c["prior"] else transfer / "panels" / c["group"].split("/")[0]
        for mode in (*WINDOWS, "swap", "swap_main"):
            for key in select_steps(mode):
                jobs.append((root, c, mode, key, panel, side))
    records = []
    with staged_dir(out) as stage_dir, Pool(workers) as pool:
        for i, (row, mat, hits) in enumerate(pool.imap(stage, jobs, chunksize=1)):
            key = f"{row['mode']}-{row['group'].replace('/', '-')}-{row['step']}.npz"
            np.savez_compressed(stage_dir / key, dist=mat, match=hits)
            records.append(dict(row, file=key, sha=digest(stage_dir / key)))
            if i % 12 == 0:
                print(i + 1, len(jobs), row["group"], flush=True)
        write_csv(stage_dir / "series.csv", records)
        atomic_json(
            stage_dir / "receipt.json",
            dict(
                plan=digest(root / "plan.json"),
                series=digest(stage_dir / "series.csv"),
                stages=len(records),
            ),
        )
    print("DONE", len(records), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--sweep", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument(
        "--side", type=int, help="Explicit sensitivity test only. Default to full canvas edge."
    )
    args = p.parse_args()
    require(args.side is None or args.side > 0, "Invalid resolution")
    compute(args.root, args.out, args.workers, args.sweep, args.transfer, args.side)
