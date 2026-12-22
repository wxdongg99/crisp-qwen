"""Which training example does each generated shape most resemble? Post-hoc audit only."""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest, hash_bytes


def coverage(winners, count):
    """Probability that two distinct usable samples choose the same source, ties split uniformly."""
    probs = []
    for ids in winners:
        if ids:
            p = np.zeros(count)
            p[ids] = 1 / len(ids)
            probs.append(p)
    n = len(probs)
    require(n > 1, "Need at least two valid generated masks")
    a = np.stack(probs)
    s = a.sum(0)
    p = s / n
    positive = p[p > 0]
    return dict(
        collision=float((s @ s - (a * a).sum()) / (n * (n - 1))),
        dominant=float(p.max()),
        coverage=float(np.exp(-positive @ np.log(positive)) / count),
        shares=p.tolist(),
    )


def support_files(root, key):
    panel = root / "inputs" / ("panel" if (root / "inputs/panel").exists() else key.split("/")[0])
    meta = read(panel / "manifest.json")
    require(digest(panel / "repeat.json") == meta["targets"]["repeat"], "Training manifest changed")
    files = {}
    for r in read(panel / "repeat.json")["rows"]:
        i = r["source"]
        if i not in files and r["group"] == key:
            require(
                r["pixels"] == meta["rows"][i]["pixels"] and meta["rows"][i]["role"] == "support",
                "Not a source mask",
            )
            f = panel / "repeat" / r["file"]
            require(digest(f) == r["sha"], "Changed training mask")
            files[i] = f
    return [files[i] for i in meta["groups"][key]["support"]]


def mask(path):
    with Image.open(path) as f:
        return np.asarray(f.convert("L")) > 0


def audit(job):
    from research.t2i.t2i_masks import symmetries, best_iou, crop
    from research.t2i.train_t2i_mask import WEIGHTS

    root, index, key, step, dest = job
    orig = [mask(f) for f in support_files(root, key)]
    bank = [(int(m.sum()), symmetries(m)) for m in orig]
    tag = f"main-{index}-{step}"
    raw = root / "results" / tag
    rec = read(raw / "result.json")
    weight = digest(root / "weights" / str(step) / key / WEIGHTS)
    require(
        rec["groups"] == [key]
        and rec["step"] == step
        and rec["weight"] == {key: weight}
        and rec["seed"] == 17001
        and rec["count"] == 64,
        "Incorrect generation",
    )
    with (root / "stats" / (tag + ".csv")).open() as f:
        stats = list(csv.DictReader(f))
    require(len(stats) == len(rec["rows"]) == 64, "Incomplete stage")
    closest = []
    for j, (row, info) in enumerate(zip(rec["rows"], stats)):
        f = raw / "mask" / key / f"{j:04d}.png"
        m = mask(f)
        require(
            digest(f) == row["mask_sha"]
            and hash_bytes(m) == row["pixels"] == info["pixels"]
            and row["index"] == j
            and row["seed"] == int(info["seed"]) == 17001 + j
            and row["valid"] == (info["usable"] == "True"),
            "Changed generation",
        )
        ids = []
        if row["valid"]:
            q = (int(m.sum()), crop(m))
            scores = [best_iou(q, item) for item in bank]
            require(abs(max(scores) - float(info["closest_iou"])) < 1e-9, "Archived IoU differs")
            ids = [i for i, s in enumerate(scores) if s == max(scores)]
        closest.append(ids)
    report = dict(
        group=key,
        step=step,
        weight=weight,
        stats=digest(root / "stats" / (tag + ".csv")),
        source=digest(raw / "result.json"),
        nearest=closest,
        **coverage(closest, len(bank)),
    )
    atomic_json(dest / (key.replace("/", "-") + f"-{step}.json"), report)
    return key, step


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sweep", "transfer", "dest"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    args.dest.mkdir(exist_ok=False, parents=True)
    todo = [
        (root, i, k, s, args.dest)
        for root in (args.sweep, args.transfer)
        for i, k in enumerate(read(root / "protocol.json")["labels"])
        for s in range(200, 1001, 100)
    ]
    with Pool(args.workers) as pool:
        for idx, result in enumerate(pool.imap_unordered(audit, todo)):
            print(idx + 1, *result, flush=True)
