"""Build opaque-guide editing pairs and disjoint fabric transfer probes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from zju_common import indexed_images, require
from zju_protocol import CLASSES as CLASSES
from zju_protocol import IMAGE_SIZE, REAL_IDS, SPLITS

GUIDE = (255, 0, 255)


def fingerprint(im):
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def prompt_for(label):
    return (
        f"Edit this grayscale textile inspection photograph ({label}). Replace the solid magenta "
        "guide with a subtle realistic weaving defect following the marked shape. Remove all "
        "magenta. Keep the surrounding gray fabric, weave texture, lighting and framing unchanged."
    )


def mark(image, mask):
    """Never expose ground-truth pixels inside the mask through the condition."""
    rgb = np.array(image.convert("RGB"))
    if mask.dtype != np.bool_ or mask.shape != rgb.shape[:2] or not mask.any() or mask.all():
        raise ValueError("Use a matching boolean region with foreground and background")
    rgb[mask] = GUIDE
    return Image.fromarray(rgb)


def interpolate(image, mask):
    """A target-blind fill from visible neighbors, also used as a null baseline."""
    src = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    src[mask] = 0
    if mask.all() or not mask.any():
        raise ValueError("Need both foreground and background")
    values = np.zeros_like(src)
    weights = np.zeros(mask.shape, dtype=np.float32)
    for axis in [0, 1]:
        for pixels, row, out, weight in zip(
            src.swapaxes(0, axis),
            mask.swapaxes(0, axis),
            values.swapaxes(0, axis),
            weights.swapaxes(0, axis),
        ):
            known, missing = np.where(~row)[0], np.where(row)[0]
            if not len(known) or not len(missing):
                continue
            distance = np.abs(missing[:, None] - known[None, :]).min(1)
            w = 1.0 / distance.astype(np.float32) ** 2
            for channel in range(3):
                out[missing, channel] += np.interp(missing, known, pixels[known, channel]) * w
            weight[missing] += w
    no_neighbors = mask & (weights == 0)
    src[no_neighbors] = src[~mask].mean(0)
    ok = mask & (weights > 0)
    src[ok] = values[ok] / weights[ok, None]
    return Image.fromarray(src.round().clip(0, 255).astype("uint8"))


def normal_rgb(path, resample):
    """Use the same spatial kernel for pilot backgrounds and independent test normals."""
    kernels = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC}
    with Image.open(path) as source:
        return source.convert("RGB").resize(IMAGE_SIZE, kernels[resample])


def export(small, raw, dest, normal_resample="lanczos"):
    from datasets import Dataset, Features
    from datasets import Image as ImageFeature
    from datasets import Value, load_dataset

    dest.mkdir(parents=True, exist_ok=False)
    (dest / "pairs").mkdir()
    cols = {"image": [], "condition": [], "caption": []}
    seen = {}
    records = []
    for label in CLASSES:
        files = list(indexed_images(small / "fabric/test" / label).values())
        if [int(p.stem) for p in files] != [i for ids in SPLITS.values() for i in ids]:
            raise ValueError(f"Missing or extra indexed ZJU samples of {label}")
        ids = json.loads((raw / f"ImageSets/Patterns/{label}.json").read_text())["normal"]["train"]
        excluded = {x.stem for x in (small / "fabric/train/good/all").iterdir()}
        ids = sorted(
            set(ids) - excluded, key=lambda x: hashlib.sha256(f"23/{label}/{x}".encode()).hexdigest()
        )
        for i, f in enumerate(files):
            key = f"{label}_{f.stem}"
            split = REAL_IDS[key]
            tgt = Image.open(f).convert("RGB")
            maskfile = small / "fabric/ground_truth" / label / (f.stem + ".png")
            mask = np.asarray(Image.open(maskfile).convert("L")) > 0
            if tgt.size != IMAGE_SIZE or mask.shape != IMAGE_SIZE or not mask.any() or mask.all():
                raise ValueError(f"Invalid pair {key}")
            digest = fingerprint(tgt)
            if digest in seen:
                raise ValueError(f"Duplicate pixels: {key} and {seen[digest]}")
            seen[digest] = key
            row = dict(
                key=key,
                label=label,
                split=split,
                filename=f.name,
                area=int(mask.sum()),
                rgb_sha256=digest,
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                caption=prompt_for(label),
            )
            # Absence means legacy bicubic. Preserve the original manifest on replay.
            if normal_resample != "bicubic":
                row["normal_resample"] = normal_resample
            folder = dest / "pairs" / key
            folder.mkdir()
            tgt.save(folder / "target.png")
            Image.fromarray(mask.astype("uint8") * 255).save(folder / "mask.png")
            guide = mark(tgt, mask)
            guide.save(folder / "guide.png")
            if split == "train":
                cols["image"].append(tgt.convert("RGBA"))
                cols["condition"].append(guide.convert("RGBA"))
                cols["caption"].append(row["caption"])
            else:
                proxy = interpolate(tgt, mask)
                require(mark(proxy, mask).tobytes() == guide.tobytes(), "Proxy changes visible pixels")
                proxy.save(folder / "proxy.png")
                identifier = ids[i - len(SPLITS["train"])]
                base = normal_rgb(raw / f"Images/{identifier}.jpg", normal_resample)
                row.update(base_id=identifier, base_sha256=fingerprint(base))
                if row["base_sha256"] in seen:
                    raise ValueError(f"Duplicate base {identifier}")
                seen[row["base_sha256"]] = key
                base.save(folder / "base.png")
                mark(base, mask).save(folder / "base_guide.png")
            records.append(row)
    (dest / "train").mkdir()
    features = Features(
        {"image": ImageFeature(), "condition": ImageFeature(), "caption": Value("string")}
    )
    Dataset.from_dict(cols, features=features).to_parquet(str(dest / "train/train.parquet"))
    real = load_dataset(str(dest / "train"), split="train")
    require(len(real) == len(CLASSES) * len(SPLITS["train"]), "Wrong training pair count")
    for j, r in enumerate(real):
        require(fingerprint(r["image"]) == fingerprint(cols["image"][j]), "Parquet changed target pixels")
        require(
            fingerprint(r["condition"]) == fingerprint(cols["condition"][j]),
            "Parquet changed guide pixels",
        )
    (dest / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print({s: sum(r["split"] == s for r in records) for s in ("train", "val", "holdout")})
    print(
        f"Verified {len(real)} training pairs and {len(records) - len(real)} disjoint same-pattern bases"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("small", "raw", "dest"):
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument(
        "--normal-resample",
        choices=("lanczos", "bicubic"),
        default="lanczos",
        help="Use bicubic only to recreate the historical pairs and normal test split.",
    )
    export(**vars(ap.parse_args()))
