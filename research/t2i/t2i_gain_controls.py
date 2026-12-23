"""Separate scale control on the old matched SGD interventions, plus new hardware controls."""

import argparse
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, write_csv
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_review import check_record
from research.t2i.t2i_gain_analysis import checked, data
from research.t2i.train_t2i_mask import WEIGHTS


def intervention(a):
    before, other, self_after = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    require(a.ndim == 3 and a.shape[0] == 4 and np.isfinite(a).all() and (before > 0).all(), "Bad trial")
    # Every template is the recipient of exactly one edge, so the two initial means coincide.
    x = 1 - other.mean(1) / before.mean(1)
    own = 1 - self_after.mean(1) / before.mean(1)
    denom = abs(x) + abs(own)
    bounded = np.divide(x, denom, out=np.zeros_like(x), where=denom > 1e-12)
    return dict(
        own=own.mean(),
        cross=x.mean(),
        raw=x.mean() / own.mean() if own.mean() > 1e-12 else None,
        ratio=bounded.mean(),
    )


def scale(old, small):
    require(digest(old / "bank/tasks.json") == digest(small / "bank/tasks.json"), "Changed training bank")
    for job in read(old / "bank/tasks.json"):
        for s in sorted(map(int, job["weights"])):
            if s < 200:
                continue
            row = dict(group=job["group"], panel="dense" if job["dense"] else "main", step=s)
            for root, d, label in [(old, 0.05, "large"), (small, 0.005, "small")]:
                path = root / "raw" / str(job["index"]) / str(s)
                meta = read(path / "done.json")
                require(
                    meta["spec"]["weight"] == job["weights"][str(s)]
                    and meta["spec"]["delta"] == d
                    and meta["sha"] == digest(path / "data.npz"),
                    "Changed intervention",
                )
                with np.load(path / "data.npz", allow_pickle=False) as z:
                    raw = z["trial"].astype(float)
                    gram = z["gram"]
                if label == "large":
                    reference = gram, raw[..., 0]
                else:
                    require(
                        np.array_equal(gram, reference[0]) and np.array_equal(raw[..., 0], reference[1]),
                        "Unpaired scale comparison",
                    )
                row.update({f"{label}_{k}": v for k, v in intervention(raw).items()})
            yield row


def device(root):
    for q in data(root / "locked/choices.csv"):
        if q["method"] != "joint" or q["panel"] != "main":
            continue
        tag = f"{int(q['seed'])}-{int(q['index'])}"
        pair = []
        for s in (int(q["selected"]), 500):
            a = read(root / f"review/main/{tag}/{s}.json")
            b = read(root / f"review/replica/{tag}/{s}.json")
            sig = a["identity"]
            require(
                digest(root / "train" / tag / "snapshots" / str(s) / WEIGHTS) == sig["weight"],
                "Local weight changed",
            )
            pair.append([check_record(x, sig).mean() for x in (a, b)])
        (p, r), (p0, r0) = pair
        yield dict(
            seed=int(q["seed"]),
            group=q["group"],
            step=int(q["selected"]),
            main=p,
            replica=r,
            base=p0,
            base_replica=r0,
            same=int(np.sign(p - p0) == np.sign(r - r0)),
        )


def costs(root):
    for site in ("", "lab", "company"):
        for i in (2, 6, 25):
            f = root / "checks" / site / f"bench-{i}.json"
            if not f.is_file():
                continue
            v = read(f)
            require(v["exact"] and v["index"] == i and v["count"] >= 5, "Benchmark changed trajectory")
            yield dict(
                site=site or "local",
                **{
                    k: v[k]
                    for k in (
                        "group",
                        "device",
                        "checkpointing",
                        "n",
                        "count",
                        "baseline",
                        "full_pct50",
                        "full_pct10",
                        "lean_pct200",
                        "exact",
                    )
                },
                full=np.median(v["full"]),
                lean=np.median(v["lean"]),
            )


def subsets(root):
    """Change only the scoring subset, never the already locked checkpoint."""
    losses = {(q["seed"], q["group"], q["step"]): q for q in data(root / "report/loss.csv")}
    methods = ("joint", "lean", "fixed500", "LAR_prior")
    for seed in (23, 47):
        picks = [
            q for q in data(root / "report/selected.csv") if q["panel"] == "main" and q["seed"] == seed
        ]
        for field in ("mse", "draw0", "draw1", "draw2", "draw3", "image0", "image1", "image2"):
            for method in methods:
                values = []
                for row in picks:
                    if row["method"] != method:
                        continue
                    curve = {s: losses[seed, row["group"], s][field] for s in range(200, 1001, 100)}
                    values.append(100 * (curve[row["selected"]] / min(curve.values()) - 1))
                require(len(values) == 28, "Missing score subset")
                yield dict(
                    seed=seed,
                    subset=field,
                    method=method,
                    mean_pct=np.mean(values),
                    within5=sum(x <= 5 for x in values),
                )


def prior_weights(root, sweep, transfer):
    """Compare checkpoint tensors, not serialized byte streams, for the repeated training seed."""
    import torch
    from safetensors.torch import load_file

    for job in read(root / "bank/plan.json"):
        i = job["index"]
        a = root / "train" / f"23-{i}" / "snapshots/500" / WEIGHTS
        b = (sweep if i < 10 else transfer) / "weights/500" / job["group"] / WEIGHTS
        x, y = load_file(str(a)), load_file(str(b))
        require(x.keys() == y.keys() and len(x) == 256, "Wrong reference LoRA")
        count = sum(torch.count_nonzero(x[k] != y[k]).item() for k in x)
        yield dict(
            group=job["group"],
            original=digest(b),
            repeat=digest(a),
            different=count,
            elements=sum(v.numel() for v in x.values()),
            exact=int(count == 0),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "small", "sweep", "transfer", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    checked(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("scale", scale(args.old, args.small)),
        ("replica", device(args.root)),
        ("bench", costs(args.root)),
        ("validation-subsets", subsets(args.root)),
        ("old-vs-new", prior_weights(args.root, args.sweep, args.transfer)),
    ):
        write_csv(args.out / (name + ".csv"), list(rows))
