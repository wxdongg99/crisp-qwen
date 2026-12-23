"""Score held-out masks, step-matched interventions and every distinct within-arm shape pair."""

import argparse
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import time

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.generation.qwen.vae import FIX_SHA
from research.t2i.t2i_split_score import reference, gallery, names, unpack
from research.t2i.t2i_split_render import SEEDS, BATCH
from research.t2i.t2i_split_metrics import measure, relative_difference
from research.t2i.t2i_split_checks import topology
from research.t2i.t2i_masks import best_iou, symmetries, crop
from research.t2i.t2i_dense_score import standard_shape
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_specialist_render import ready
from research.t2i.t2i_specialists import WEIGHTS, EH, FG

METHODS = "ABCEH"
PAIRS = {
    "EH": ("AC", "AE", "CE", "AH", "BH", "CH", "EH"),
    "FG": ("AC", "AF", "CF", "AG", "BG", "CG", "FG"),
}


@lru_cache(maxsize=16)
def masks(prior, root, key, methods="EH"):
    old = unpack(prior / "results" / key)
    with np.load(root / "results" / key / "masks.npz", allow_pickle=False) as f:
        new = np.unpackbits(f["masks"], axis=-1).astype(bool)
    require(methods in PAIRS, "Invalid comparison")
    require(
        new.shape == (4 if methods == "EH" else 3, BATCH, 256, 256) and np.array_equal(new[0], old[0]),
        "A control mismatch",
    )
    result = dict(A=old[0], B=old[1], C=old[2])
    result.update(zip(methods, new[1:3]))
    if methods == "EH":
        result["preview"] = new[3]
    return result


def check_batch(prior, root, job, methods="EH"):
    key = job["key"]
    x = root / "results" / key
    m = read(x / "full.json")
    require(
        m["job"] == job
        and m["weights"]["base"] == job["weight"]
        and m["device"] == job["device"]
        and m["sha"] == digest(x / "masks.npz")
        and m["vae"]["weights_sha"] == FIX_SHA
        and m["trace"]["initial"] == job["initial"]
        and m["trace"]["A"] == job["control"],
        "Wrong paired run",
    )
    if methods == "FG":
        require(m["trace"]["G_branch"] == job["anchor"], "G diverged before the switch")
    for arm in FG if methods == "FG" else EH:
        require(
            digest(root / "weights" / f"{job['index']}-{arm}" / WEIGHTS) == m["weights"][arm],
            "New weight drift",
        )
    old = prior / "results" / key
    info = read(old / "run.json")
    require(
        info["sha"] == digest(old / "masks.npz")
        and info["seeds"] == job["seeds"]
        and info["trace"]["A"] == job["control"]
        and info["trace"]["300"] == job["anchor"],
        "Historical mismatch",
    )
    masks(prior, root, key, methods)
    return digest(x / "full.json")


def one(args):
    prior, root, g, ref, keys, j, arm, seed, methods = args
    packed = masks(prior, root, keys[-1], methods)
    m = packed[arm][j]
    banks, indices, _ = gallery(*ref)
    row = measure(m, g, banks)
    row.update(group=g, arm=arm, seed=seed, support_ids=indices[g])
    q = []
    if row["usable"]:
        s = standard_shape(m)
        template = int(s.sum()), symmetries(s)
        for key in keys:
            for v in masks(prior, root, key, methods)[arm][: (j if key == keys[-1] else BATCH)]:
                if valid(v):
                    b = standard_shape(v)
                    q.append(1 - best_iou((int(b.sum()), crop(b)), template))
    row.update(pair_count=len(q), pair_sum=sum(q), pair_near=sum(d <= 0.2 + 1e-12 for d in q))
    if arm == methods[0]:
        routes = "ABC" + methods
        allgood = all(valid(packed[k][j]) for k in routes)
        row["effects"] = (
            {pair: relative_difference(packed[pair[0]][j], packed[pair[1]][j]) for pair in PAIRS[methods]}
            if allgood
            else {}
        )
        row["topology"] = {k: topology(packed[k][j]) for k in routes if valid(packed[k][j])}
    return row


def score(prior, root, sweep, transfer, workers, watch, methods="EH"):
    tasks = read(prior / "inputs/plan.json")
    jobs = {j["key"]: j for j in read(root / "conditions/jobs.json")["jobs"]}
    dest = root / "scores"
    dest.mkdir(exist_ok=True)
    pending = set(jobs)
    with Pool(workers) as pool:
        while pending:
            done = []
            for key in sorted(pending):
                job = jobs[key]
                i = job["index"]
                mode = job["mode"]
                task = tasks[i]
                keys = names(task, mode, job["seeds"][-1] - SEEDS[mode][0] + 1)
                require(key == keys[-1] and task["group"] == job["group"], "Wrong comparison")
                if not ready(root, i, FG if methods == "FG" else EH) or not all(
                    (root / "results" / k / "full.json").exists() for k in keys
                ):
                    continue
                stamp = [check_batch(prior, root, jobs[k], methods) for k in keys]
                out = dest / (key + ".json")
                if out.exists():
                    require(read(out)["inputs"] == stamp, "Scores changed")
                else:
                    ref = reference(task, sweep, transfer)
                    samples = pool.map(
                        one,
                        [
                            (prior, root, task["group"], ref, keys, j, arm, seed, methods)
                            for arm in methods
                            for j, seed in enumerate(job["seeds"])
                        ],
                        chunksize=1,
                    )
                    atomic_json(out, dict(inputs=stamp, rows=samples))
                    print(time.strftime("%T"), key, len(pending) - len(done) - 1, "left", flush=True)
                done.append(key)
            pending.difference_update(done)
            if not watch:
                break
            if pending and not done:
                time.sleep(6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "root", "sweep", "transfer"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--methods", choices=PAIRS, default="EH")
    score(**vars(p.parse_args()))
