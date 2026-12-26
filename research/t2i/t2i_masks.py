"""Audit text-only mask sampling. A translation and rigid-symmetry check for copying."""

import argparse
import shutil
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label

from crisp_qwen.data.spec import component
from research.t2i.t2i_mask_render import DEFAULT_THRESHOLD, binarize, mask_threshold, valid
from crisp_qwen.core.io import read, require, write_csv, staged_dir, atomic_json
from crisp_qwen.core.hashing import digest, hash_bytes

cv2.setNumThreads(1)


def crop(mask):
    y, x = np.nonzero(mask)
    require(len(x) > 0, "Empty mask")
    return np.ascontiguousarray(mask[y.min() : y.max() + 1, x.min() : x.max() + 1], dtype=np.uint8)


def symmetries(mask):
    a = crop(mask)
    return [np.ascontiguousarray(t) for k in range(4) for t in (np.rot90(a, k), np.rot90(a, k)[:, ::-1])]


def best_iou(query, reference, lower=0.0):
    """Best IoU over integer translations, 90-degree rotations and reflections, with no resizing."""
    count, templates = reference
    n, pixels = query
    if min(count, n) / max(count, n) <= lower:
        return lower
    best = lower
    for t in templates:
        h, w = t.shape
        pad = cv2.copyMakeBorder(pixels, h - 1, h - 1, w - 1, w - 1, cv2.BORDER_CONSTANT, value=0)
        hits = round(cv2.minMaxLoc(cv2.matchTemplate(pad, t, cv2.TM_CCORR))[1])
        best = max(best, hits / (n + count - hits))
    return best


def support(meta, masks):
    bank = {}
    for key, g in meta["groups"].items():
        bank[key] = [(int(masks[i].sum()), symmetries(masks[i])) for i in g["support"]]
    return bank


def describe(mask, key, bank, min_mask_area=1):
    y, x = np.nonzero(mask)
    zero = dict(
        usable=False, area_pct=100 * len(x) / mask.size, pieces=0, cell=-1, match=0.0, closest_iou=0.0
    )
    if not valid(mask, min_mask_area):
        return zero
    parts, _ = label(mask, structure=np.ones((3, 3), dtype=bool))
    scores = {}
    query = len(x), crop(mask)
    for group, items in bank.items():
        if group.split("/")[0] != key.split("/")[0]:
            continue
        best = 0.0
        for ref in items:
            best = best_iou(query, ref, best)
        scores[group] = best
    nearest = [k for k, v in scores.items() if v == max(scores.values())]
    cell = int(4 * y.mean() / mask.shape[0]) * 4 + int(4 * x.mean() / mask.shape[1])
    return dict(
        usable=True,
        area_pct=zero["area_pct"],
        pieces=int((np.bincount(parts.ravel())[1:] >= 3).sum()),
        cell=cell,
        match=float(key in nearest) / len(nearest),
        closest_iou=scores[key],
    )


def inspect(source, references, bank, key, i, row, exact, min_mask_area=1, threshold=DEFAULT_THRESHOLD):
    name = f"{i:04d}.png"
    maskfile = source / "mask" / key / name
    png = source / "raw" / key / name
    require(digest(maskfile) == row["mask_sha"] and digest(png) == row["raw_sha"], "Changed file")
    with Image.open(maskfile) as x, Image.open(png) as im:
        mask = np.asarray(x) > 0
        require(
            mask.shape == references.shape[1:]
            and np.array_equal(mask, binarize(im, threshold))
            and hash_bytes(mask) == row["pixels"]
            and valid(mask, min_mask_area) == row["valid"],
            "Mask replay differs",
        )
    return dict(
        group=key,
        index=i,
        seed=row["seed"],
        pixels=row["pixels"],
        exact=row["pixels"] in exact,
        **describe(mask, key, bank, min_mask_area),
    )


def summarize(rows, real):
    out = []
    for key in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == key]
        good = [r for r in subset if r["usable"]]
        ref = [r for r in real if r["group"] == key]
        real_med = median(x["area_pct"] for x in ref)
        med = median(x["area_pct"] for x in subset)
        out.append(
            dict(
                group=key,
                count=len(subset),
                valid=len(good),
                distinct=len({x["pixels"] for x in good}),
                area_pct=med,
                reference_pct=real_med,
                abs_diff_pp=abs(med - real_med),
                pieces=mean(x["pieces"] for x in good) if good else 0,
                occupied_cells=len({x["cell"] for x in good}),
                match_pct=100 * mean(x["match"] for x in subset),
                exact=sum(x.get("exact", False) for x in good),
                aligned80=sum(x["closest_iou"] >= 0.8 for x in good),
                aligned_mean=mean(x["closest_iou"] for x in good) if good else 0,
            )
        )
    return out


def export_bank(source, root, rows):
    """Preserve the first valid non-copy of each bitmap and keep its original seed ID."""
    chosen = []
    seen = set()
    for row in rows:
        identity = (row["group"], row["pixels"])
        if not row["usable"] or row["exact"] or identity in seen:
            continue
        seen.add(identity)
        category, defect = map(component, row["group"].split("/"))
        relative = Path(category) / defect / f"{row['index']:04d}.png"
        dst = root / "bank" / relative
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source / "mask" / relative, dst)
        with Image.open(dst) as im:
            require(hash_bytes(np.asarray(im) > 0) == row["pixels"], "Changed exported mask")
        chosen.append(dict(file=str(relative), seed=row["seed"], sha=digest(dst)))
    atomic_json(root / "bank.json", chosen)
    return len(chosen)


def reference_data(panel):
    meta = read(panel / "manifest.json")
    require(digest(panel / "reference.npy") == meta["reference"], "Changed masks")
    ref = np.load(panel / "reference.npy", allow_pickle=False)
    require(
        len(ref) == len(meta["rows"])
        and all(hash_bytes(v) == r["pixels"] for v, r in zip(ref, meta["rows"])),
        "Changed reference identity",
    )
    bank = support(meta, ref)
    real = [
        dict(group=r["group"], index=i, pixels=r["pixels"], **describe(ref[i], r["group"], bank))
        for i, r in enumerate(meta["rows"])
        if r["role"] == "evaluation"
    ]
    return meta, ref, bank, real


def audit(panel, source, dest, arm):
    meta, ref, bank, real = reference_data(panel)
    with staged_dir(dest) as stage:
        write_csv(stage / "real.csv", real)
        write_csv(stage / "reference.csv", summarize(real, real))
        launch = read(source / "result.json")
        require(launch["manifest"] == digest(panel / "manifest.json"), "Different text/source manifest")
        require(bool(arm) == (launch["weight"] is not None), "Specify the training arm for a LoRA")
        exact = {r["pixels"] for r in meta["rows"] if r["role"] == "support"}
        if arm:
            file = panel / (arm + ".json")
            require(digest(file) == meta["targets"][arm], "Changed target records")
            exact = {r["pixels"] for r in read(file)["rows"]}
        n = launch["count"]
        minimum = launch.get("min_mask_area", 1)
        threshold = mask_threshold(launch.get("mask_threshold", DEFAULT_THRESHOLD))
        require(type(minimum) is int and 1 <= minimum < ref[0].size, "Invalid minimum mask area")
        groups = launch.get("groups", list(bank))
        require(
            groups and set(groups) <= set(bank) and len(set(groups)) == len(groups),
            "Invalid group selection",
        )
        group_rows = {(r["group"], r["index"]): r for r in launch["rows"]}
        require(
            len(launch["rows"]) == len(group_rows) == n * len(groups), "Need all labels and unique slots"
        )
        rows = []
        for key in groups:
            for i in range(n):
                rec = group_rows[key, i]
                require(rec["seed"] == launch["seed"] + i, "Unpaired seed")
                rows.append(inspect(source, ref, bank, key, i, rec, exact, minimum, threshold))
            print(key, "checked", flush=True)
        exported = export_bank(source, stage, rows)
        write_csv(stage / "per_mask.csv", rows)
        write_csv(stage / "summary.csv", summarize(rows, real))
        atomic_json(
            stage / "verified.json",
            dict(
                source=digest(source / "result.json"),
                reference=meta["reference"],
                count=len(rows),
                exported=exported,
                min_mask_area=minimum,
                mask_threshold=threshold,
                valid=sum(r["usable"] for r in rows),
                exact=sum(r["exact"] for r in rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("panel", "source", "dest"):
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--arm", choices=["repeat", "augment"])
    audit(**vars(p.parse_args()))
