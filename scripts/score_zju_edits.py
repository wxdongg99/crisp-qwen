"""Raw 256px edit diagnostics. AP of change from input is not downstream AP-P."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score


def pixels(p):
    with Image.open(p) as im:
        rgba = np.asarray(im.convert("RGBA")).astype("float32")
    assert rgba.shape == (256, 256, 4)
    return rgba[:, :, :3], rgba[:, :, 3]


def diagnostics(image, alpha, src, mask, target=None):
    def gray(x):
        return x.mean(2)

    diff = np.abs(gray(image) - gray(src))
    far = maximum_filter(mask, 17) == 0
    inner = float(diff[mask].mean())
    outer = float(diff[~mask].mean())
    result = dict(
        area=float(mask.mean()),
        inside=inner,
        outside=outer,
        far=float(diff[far].mean()),
        gain=inner - outer,
        edit_ap=float(average_precision_score(mask.ravel(), diff.ravel())),
        tint=float((image.max(2) - image.min(2))[mask].mean()),
        pink_fraction=float(
            (((image[:, :, 0] - image[:, :, 1]) > 25) & ((image[:, :, 2] - image[:, :, 1]) > 25))[
                mask
            ].mean()
        ),
        alpha_min=float(alpha.min()),
    )
    if target is not None:
        result["target_mae"] = float(np.abs(gray(image) - gray(target))[mask].mean())
        result["null_mae"] = float(np.abs(gray(src) - gray(target))[mask].mean())
    return result


def score(root, include_ti=True, only_lora=False):
    modes = {"ldm": "ldm_control", "recon": "ldm_control", "qwen": "qwen_control", "lora": "qwen_control"}
    if include_ti:
        modes["tokens"] = "ti_control"
    if only_lora:
        modes = {"lora": "qwen_control"}
    records = []
    for key, folder in modes.items():
        index = {}
        for line in (root / folder / "records.jsonl").read_text().splitlines():
            obj = json.loads(line)
            if obj.get("mode", obj.get("kind")) != key:
                continue
            slot = (obj["key"], obj["seed"])
            if slot in index:
                raise ValueError(f"Duplicate {key} {slot}")
            index[slot] = obj
        if len(index) != 96:
            raise ValueError(f"Incomplete {key}: {len(index)}/96")
        for r in json.loads((root / "data/manifest.json").read_text()):
            split = r["split"]
            if split == "train":
                continue
            d = root / "data/pairs" / r["key"]
            mask = np.asarray(Image.open(d / "mask.png")) > 0
            source = "base" if split == "holdout" else "proxy"
            src, _ = pixels(d / f"{source}.png")
            gt = pixels(d / "target.png")[0] if split == "val" else None
            imgs = []
            for seed in (42, 43):
                p = root / folder / key / str(seed) / (r["key"] + ".png")
                receipt = index[r["key"], seed]
                if hashlib.sha256(p.read_bytes()).hexdigest() != receipt["sha256"]:
                    raise ValueError(f"Changed: {p}")
                if key in ("qwen", "lora", "tokens"):
                    img = Image.open(d / ("base_guide.png" if split == "holdout" else "guide.png")).convert(
                        "RGBA"
                    )
                    assert hashlib.sha256(img.tobytes()).hexdigest() == receipt["condition_sha"]
                    assert receipt["steps"] == 40 and receipt["prompt"] == r["caption"]
                x, a = pixels(p)
                imgs.append(x)
                records.append(
                    dict(
                        key=r["key"],
                        split=split,
                        pattern=r["label"],
                        mode=key,
                        seed=seed,
                        **diagnostics(x, a, src, mask, gt),
                    )
                )
            variability = float(np.abs(imgs[0] - imgs[1])[mask].mean())
            for row in records[-2:]:
                row["diversity"] = variability
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--no-ti", action="store_true")
    ap.add_argument("--only-lora", action="store_true")
    args = ap.parse_args()
    rows = score(args.root, not args.no_ti, args.only_lora)
    base = "lora_edits" if args.only_lora else ("early" if args.no_ti else "edits")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (args.root / (base + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for split in ("val", "holdout"):
        for mode in dict.fromkeys(row["mode"] for row in rows):
            result = [r for r in rows if r["split"] == split and r["mode"] == mode]
            record = {"split": split, "mode": mode, "n": len(result)}
            for metric in result[0]:
                if metric in ("key", "split", "pattern", "mode", "seed"):
                    continue
                record[metric] = float(np.mean([x[metric] for x in result]))
            summary.append(record)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in record.items()})
    (args.root / (base + ".json")).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
