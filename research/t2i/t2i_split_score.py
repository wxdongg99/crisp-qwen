"""Incremental fixed-panel scoring with immutable per-batch evidence."""

import argparse
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import time
import numpy as np

from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import FIX_SHA
from research.t2i.t2i_split_render import ARMS, SEEDS, BATCH, split_at
from research.t2i.t2i_validation import references
from research.t2i.t2i_masks import crop, symmetries, best_iou
from research.t2i.t2i_dense_score import standard_shape
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_split_metrics import bank, measure, descriptor, cross


def names(job, mode, n):
    return [f"{mode}-{job['index']:02d}-{i:02d}" for i in range(0, n, BATCH)]


def check(folder, job, mode, start, code):
    rec = read(folder / "run.json")
    seeds = list(range(SEEDS[mode][0] + start, SEEDS[mode][0] + start + BATCH))
    require(
        rec["task"] == job
        and rec["mode"] == mode
        and rec["seeds"] == seeds
        and rec["arms"] == {k: list(v) for k, v in ARMS.items()}
        and rec["worker"] == job[mode]
        and rec["code"] == code
        and rec["vae"]["weights_sha"] == FIX_SHA
        and rec["vae_slicing"]
        and split_at(rec["times"]) == rec["cut"] == 25
        and rec["sha"] == digest(folder / "masks.npz"),
        f"Wrong batch: {folder}",
    )
    trace = rec["trace"]
    require(
        set(trace) == {"initial", "300", "800", *ARMS}
        and all(len(x) == len(set(x)) == BATCH for x in trace.values()),
        "Missing or repeated latent",
    )
    return rec


@lru_cache(maxsize=10)
def packed(path):
    with np.load(path / "masks.npz", allow_pickle=False) as data:
        m = data["masks"]
    require(m.shape == (6, BATCH, 256, 32) and m.dtype == np.uint8, "Invalid masks")
    return m


def unpack(folder):
    return np.unpackbits(packed(folder), axis=-1).astype(bool)


@lru_cache(maxsize=3)
def gallery(ref, cat, sha):
    require(digest(ref / "manifest.json") == sha, "Training panel changed")
    meta, masks, val = references(ref)
    train = {g: v["support"] for g, v in meta["groups"].items() if g.split("/")[0] == cat}
    ids = {g: val[g] for g in train}
    known = {row["pixels"] for row in meta["rows"] if row["role"] == "support"}
    banks = bank(masks, train, False), bank(masks, train, True), bank(masks, ids, True), known
    truth = {g: [descriptor(masks[i]) for i in vs] for g, vs in ids.items()}
    return banks, train, truth


def reference(job, sweep, transfer):
    cat = job["group"].split("/")[0]
    folder = sweep / "inputs/panel" if job["kind"] == "sweep" else transfer / "panels" / cat
    return folder, cat, job["panel"]


def score_item(args):
    paths, ref, g, arm, pos, seed = args
    banks, indices, _ = gallery(*ref)
    j = list(ARMS).index(arm)
    planes = packed(paths[-1])[:4, pos]
    masks = np.unpackbits(planes, axis=-1).astype(bool)
    m = masks[j]
    r = measure(m, g, banks)
    r.update(arm=arm, seed=seed, support_ids=indices[g])
    if j == 0:
        r["effects"] = cross(dict(zip(ARMS, masks)))
    distances = []
    if r["usable"]:
        s = standard_shape(m)
        template = int(s.sum()), symmetries(s)
        for path in paths:
            previous = packed(path)[j, : (pos if path == paths[-1] else BATCH)]
            for v in np.unpackbits(previous, axis=-1).astype(bool):
                if not valid(v):
                    continue
                a = standard_shape(v)
                distances.append(1 - best_iou((int(a.sum()), crop(a)), template))
    r.update(
        pair_count=len(distances),
        pair_sum=sum(distances),
        pair_near=sum(d <= 0.2 + 1e-12 for d in distances),
    )
    return r


def evaluate(root, sweep, transfer, workers, watch):
    todo = {}
    for job in read(root / "inputs/plan.json"):
        for mode, (first, n) in SEEDS.items():
            for i, key in enumerate(names(job, mode, n)):
                todo[key] = job, mode, i * BATCH
    require(len(todo) == 168, "Incomplete experiment")
    code = read_code(root)
    out = root / "scores"
    out.mkdir(exist_ok=True)
    with Pool(workers) as pool:
        while todo:
            available = False
            for key in list(todo):
                job, mode, start = todo[key]
                paths = [root / "results" / k for k in names(job, mode, start + BATCH)]
                if not all((d / "run.json").is_file() for d in paths):
                    continue
                available = True
                rec = check(paths[-1], job, mode, start, code)
                sha = [digest(p / "run.json") for p in paths]
                f = out / (key + ".json")
                if f.exists():
                    require(read(f)["inputs"] == sha, "Changed prior masks")
                else:
                    ref = reference(job, sweep, transfer)
                    rows = pool.map(
                        score_item,
                        [
                            (paths, ref, job["group"], arm, i, seed)
                            for arm in ARMS
                            for i, seed in enumerate(rec["seeds"])
                        ],
                        chunksize=1,
                    )
                    atomic_json(f, dict(inputs=sha, rows=rows))
                    print(time.strftime("%H:%M:%S"), key, len(todo) - 1, "left", flush=True)
                del todo[key]
            if not watch:
                break
            if todo and not available:
                time.sleep(6)
    print(len(todo), "batches pending", flush=True)


def read_code(root):
    sha = (root / "checks/code.sha").read_text().split()[0]
    require(len(sha) == 64, "Missing code identity")
    return sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "sweep", "transfer"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--watch", action="store_true")
    evaluate(**vars(p.parse_args()))
