"""Summarize image-level records, including a fixed bottom quintile and paired intervals."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image

from crisp_qwen.core.io import atomic_json, read, require, write_csv


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows, fields):
    result = {field: mean(float(r[field]) for r in rows) for field in fields}
    result.update(
        n=len(rows),
        positive=sum(float(r["phase"]) > 0 for r in rows),
        peak_vs_neighbors_median=median(
            float(r["energy"]) / max(float(r["nearby"]), 1e-30) for r in rows
        ),
    )
    return result


def paired(q, f, fields):
    keys = [r["key"] for r in q]
    require(len(set(keys)) == len(keys) and keys == [r["key"] for r in f], "Unpaired measurements")
    rng = np.random.default_rng(20261216)
    ids = rng.integers(0, len(q), size=(10000, len(q)))
    for field in fields:
        delta = np.array([float(b[field]) - float(a[field]) for a, b in zip(q, f)])
        lo, hi = np.percentile(delta[ids].mean(1), [2.5, 97.5])
        yield dict(
            metric=field,
            n=len(q),
            fix_minus_stock=float(delta.mean()),
            lower=float(lo),
            upper=float(hi),
            lower_count=int((delta < 0).sum()),
        )


def run(root):
    records = load(root / "metrics.csv") + load(root / "fp32.csv")
    summary, comparisons = [], []
    fields = list(records[0])[7:]
    for size in ("256", "512"):
        items = [r for r in records if r["size"] == size]
        for group in ["all", "small", "holdout", *sorted({r["label"] for r in items})]:
            arms = {}
            for model in dict.fromkeys(r["model"] for r in items):
                rows = [
                    r
                    for r in items
                    if r["model"] == model
                    and (
                        group == "all"
                        or r["label"] == group
                        or r["split"] == group
                        or (group == "small" and r["small"] == "True")
                    )
                ]
                require(len(rows) == {"all": 72, "small": 15, "holdout": 36}.get(group, 18), group)
                summary.append(dict(size=size, group=group, model=model, **summarize(rows, fields)))
                arms[model] = rows
            for result in paired(
                arms["qwen"],
                arms["fix"],
                ["amplitude", "energy", "fg_mae", "fg_psnr", "bg_mae", "fg_lpips", "bg_lpips"],
            ):
                comparisons.append(dict(size=size, group=group, **result))
    write_csv(root / "summary.csv", summary)
    write_csv(root / "paired.csv", comparisons)
    rows = load(root / "generated.csv")
    summary = []
    for model in dict.fromkeys(r["model"] for r in rows):
        subset = [r for r in rows if r["model"] == model]
        summary.append(dict(model=model, **summarize(subset, list(rows[0])[3:])))
    write_csv(root / "generated-summary.csv", summary)
    if (root / "same-latent.csv").exists():
        items = load(root / "same-latent.csv")
        q, f = ([r for r in items if r["model"] == name] for name in ("stock", "fix"))
        require(len(q) == len(f) == 32, "Expected the same 32 samples")
        metrics = ["amplitude", "energy", "tile_rms", "output_amp", "inside", "outside"]
        result = dict(
            stock=summarize(q, metrics), fix=summarize(f, metrics), paired=list(paired(q, f, metrics))
        )
        atomic_json(root / "same-latent-summary.json", result)
    for row in summary:
        print(row["model"], row["n"], row["amplitude"])


def gallery(root):
    """Serialize native grayscale samples for an offline nearest-neighbor diagnostic viewer."""
    pairs = read(root / "inputs/pairs.json")
    assets = root / "images"
    assets.mkdir(exist_ok=True)
    models = ["qwen", "fix", "wan21", "wan22"]
    metrics = load(root / "metrics.csv")
    cases = []
    for size in (256, 512):
        bank = {model: np.load(root / model / f"recon{size}.npy", mmap_mode="r") for model in models}
        for i, r in enumerate(pairs):
            key = r["key"]
            with np.load(root / "inputs" / (key + ".npz")) as f:
                image, mask = f[f"x{size}"], f[f"m{size}"]
            ys, xs = np.where(mask)
            pos = np.argmin((ys - np.median(ys)) ** 2 + (xs - np.median(xs)) ** 2)
            filename = f"{key}-{size}"
            layers = [image, mask.astype(np.uint8) * 255]
            errors = []
            for model in models:
                rgb = (bank[model][i, :3].astype(float) + 1) * 127.5
                layers.append(np.rint(rgb.mean(0)).astype(np.uint8))
                errors.append(np.clip(128 + (rgb.mean(0) - image) * 32, 0, 255).round().astype(np.uint8))
            layers.extend(errors)
            # Encode only the data layer, preserving all native pixels; the browser draws the views.
            Image.fromarray(np.vstack(layers)).save(assets / (filename + ".png"))
            m = {v["model"]: v for v in metrics if v["key"] == key and int(v["size"]) == size}
            cases.append(
                dict(
                    key=key,
                    size=size,
                    small=r["small"],
                    xy=[int(xs[pos]), int(ys[pos])],
                    area=int(mask.sum()),
                    file="images/" + filename + ".png",
                    values=[
                        [float(m[k][t]) for t in ("amplitude", "fg_mae", "fg_lpips")] for k in models
                    ],
                )
            )
    template = Path(__file__).with_name("viewer.html").read_text()
    (root / "GALLERY.html").write_text(
        template.replace("__CASES__", json.dumps(cases, separators=(",", ":")))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gallery", action="store_true")
    args = p.parse_args()
    run(args.root)
    if args.gallery:
        gallery(args.root)
