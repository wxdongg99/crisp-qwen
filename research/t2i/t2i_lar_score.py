"""Re-evaluate all disjoint confirmation seeds using the original T2I shape metric."""

import argparse
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
from statistics import mean
import numpy as np
from research.t2i.t2i_lar import locked, load_csv
from research.t2i.t2i_lar_check import RULES, SEED, N, confirm_steps
from research.t2i.t2i_selection import quality
from research.t2i.t2i_transfer import generation_score
from research.t2i.t2i_validation import references
from crisp_qwen.generation.qwen.vae import FIX_SHA
from crisp_qwen.core.io import require, write_csv, read, staged_dir
from crisp_qwen.core.hashing import digest


def check_slots(rows, group):
    require(
        len(rows) == N
        and all(
            r["index"] == i and r["seed"] == SEED + i and r["group"] == group for i, r in enumerate(rows)
        ),
        "Seed mismatch",
    )


@lru_cache(maxsize=5)
def panel(folder):
    from research.t2i.t2i_masks import support

    meta, raw, ids = references(folder)
    return raw, ids, support(meta, raw), {r["pixels"] for r in meta["rows"] if r["role"] == "support"}


def score(job):
    from research.t2i.t2i_masks import inspect

    folder, root, g, s, weight, lock, part = job
    ref, ids, bank, seen = panel(folder)
    src = root / g / str(s)
    r = read(src / "result.json")
    require(
        (r["group"], r["step"], r["weight"], r["lock"], r["vae"]["weights_sha"])
        == (g, s, weight, lock, FIX_SHA),
        "Changed confirmation inputs",
    )
    require(
        (r["seed"], r["count"], r["batch"], r["steps"], r["size"], r["cfg"])
        == (SEED, N, 16, 40, 256, 1.0),
        "Changed sampler",
    )
    check_slots(r["rows"], g)
    images = [dict(step=s, **inspect(src, ref, bank, g, i, x, seen)) for i, x in enumerate(r["rows"])]
    q = quality(images, [100 * ref[i].mean() for i in ids[g]])
    return (
        dict(
            part=part,
            group=g,
            step=s,
            device=r["device"],
            quality=generation_score(q),
            near_rate=q["near"] / N,
            **q,
        ),
        images,
    )


def run(args):
    plans = locked(args.lock)
    hashes = {(r["group"], int(r["step"])): r["weight"] for r in load_csv(args.lock / "signals.csv")}
    jobs = []
    for g, d in plans.items():
        cat = g.split("/")[0]
        prior = cat in ("grid", "leather")
        folder = args.sweep / "inputs/panel" if prior else args.transfer / "panels" / cat
        for s in confirm_steps(d):
            jobs.append(
                (
                    folder,
                    args.fresh,
                    g,
                    s,
                    hashes[g, s],
                    digest(args.lock / "lock.json"),
                    "prior" if prior else "transfer",
                )
            )
    require(
        {f.parent for f in args.fresh.glob("*/*/*/result.json")}
        == {args.fresh / g / str(s) for _, _, g, s, *_ in jobs},
        "Missing or extra generations",
    )
    with Pool(args.workers) as pool:
        result = pool.map(score, jobs, chunksize=1)
    scores = {(r["group"], r["step"]): r for r, _ in result}
    summaries = []
    for part in ("prior", "transfer"):
        groups = sorted(g for g in plans if scores[g, 1000]["part"] == part)
        for rule in (*RULES, "500", "1000"):
            selected = [
                scores[g, int(rule) if rule.isdecimal() else (plans[g][rule] or 1000)] for g in groups
            ]
            require(
                all(r["device"] == scores[r["group"], 1000]["device"] for r in selected),
                "Device mismatch",
            )
            delta = np.array([r["quality"] - scores[r["group"], 1000]["quality"] for r in selected])
            lo, hi = np.percentile(
                np.random.default_rng(9917).choice(delta, size=(10000, len(groups))).mean(1), [2.5, 97.5]
            )
            summaries.append(
                dict(
                    part=part,
                    rule=rule,
                    n=N * len(groups),
                    steps=sum(r["step"] for r in selected),
                    delta1000=mean(delta),
                    low=lo,
                    high=hi,
                    **{
                        k: mean(r[k] for r in selected)
                        for k in ("quality", "shape", "fresh", "valid_rate", "near_rate", "w1_pp")
                    },
                )
            )
    with staged_dir(args.out) as dest:
        write_csv(dest / "summary.csv", summaries)
        write_csv(dest / "outcomes.csv", list(scores.values()))
        write_csv(dest / "seeds.csv", [v for _, rows in result for v in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sweep", "transfer", "fresh", "lock", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
