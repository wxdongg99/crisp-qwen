"""Build text-only DreamBooth targets from the training slice of an anomaly dataset."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.data.adapters.anomalydiffusion import binary, labels_for, matched, resize, split_keys
from crisp_qwen.data.spec import profile
from research.t2i.t2i_policy import data_defaults
from crisp_qwen.core.io import atomic_json, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes


def prompt(category, defect):
    return (
        f"A binary segmentation mask for a {defect.replace('_', ' ')} defect on {category.replace('_', ' ')}. "
        "Only the small irregular solid white defect region on a completely black background. "
        "No texture, shading, borders or text."
    )


def translated(mask, rng):
    """Rigid 90-degree rotations and translations with all foreground pixels retained."""
    turned = np.rot90(mask, rng.randrange(4))
    if rng.randrange(2):
        turned = turned[:, ::-1]
    y, x = np.nonzero(turned)
    dy = rng.randint(-int(y.min()), turned.shape[0] - 1 - int(y.max()))
    dx = rng.randint(-int(x.min()), turned.shape[1] - 1 - int(x.max()))
    result = np.zeros_like(mask)
    result[y + dy, x + dx] = True
    require(result.sum() == mask.sum(), "Lost foreground")
    return result


def collect(root, spec, categories):
    groups = {}
    rows = []
    masks = []
    for category in categories:
        for label in labels_for(spec, root, category, None):
            pairs = matched(root / category, label, spec["mask_suffix"])
            split = split_keys(spec, label, len(pairs))
            n = len(split["train"])
            key = f"{category}/{label}"
            require(key not in groups, "Repeated category")
            groups[key] = dict(prompt=prompt(category, label), support=[], evaluation=[])
            for i, (image, gt) in enumerate(pairs):
                source = binary(gt)
                with Image.open(image) as im:
                    require(im.size == source.size, f"Image/mask geometry differs: {gt}")
                mask = np.asarray(resize(source, spec["resize"], mask=True)) > 0
                require(mask.any() and not mask.all(), f"Invalid resized mask: {gt}")
                role = "support" if i < n else "evaluation"
                groups[key][role].append(len(rows))
                rows.append(
                    dict(
                        group=key,
                        role=role,
                        image=image.name,
                        file=str(gt.relative_to(root)),
                        sha=digest(gt),
                        pixels=hash_bytes(mask),
                        area=int(mask.sum()),
                    )
                )
                masks.append(mask)
    require(groups, "Empty dataset")
    refs = {r["pixels"] for r in rows if r["role"] == "evaluation"}
    require(
        all(r["pixels"] not in refs for r in rows if r["role"] == "support"), "Overlapping mask pixels"
    )
    return groups, rows, np.stack(masks)


def build(
    root, dataset, categories, out, per_class=None, seed=23, descriptions=None, plain_prompts=False
):
    spec = profile(dataset)
    require(spec["layout"] == "anomalydiffusion", "Expected product/defect folders")
    groups, rows, masks = collect(root, spec, categories)
    if not plain_prompts:
        texts, default_count = (
            data_defaults(spec, groups)
            if descriptions is None
            else (json.loads(descriptions.read_text()), None)
        )
        if per_class is None:
            per_class = default_count
        for key, group in groups.items():
            if descriptions is None and key not in texts:
                continue
            shape = texts.get(key)
            require(isinstance(shape, str) and shape.strip(), f"Missing shape description for {key}")
            group["prompt"] = (
                f"Binary segmentation mask. {shape} Pure black background. No texture, shading, borders or text."
            )

    multiple = 1
    for g in groups.values():
        n = len(g["support"])
        multiple = multiple * n // math.gcd(multiple, n)
    # The pinned trainer consumes complete batches of four per label.
    per_class = multiple * 4 // math.gcd(multiple, 4) if per_class is None else per_class
    require(
        0 < per_class <= 4096 and per_class % multiple == 0,
        f"Use a positive multiple of {multiple} up to 4096",
    )
    heldout = {r["pixels"] for r in rows if r["role"] == "evaluation"}
    with staged_dir(out) as stage:
        np.save(stage / "reference.npy", masks)
        for mode in ("repeat", "augment"):
            folder = stage / mode
            folder.mkdir()
            records = []
            index = []
            for key, g in groups.items():
                used = set()
                for j in range(per_class):
                    ids = g["support"]
                    idx = ids[j % len(ids)]
                    original = masks[idx]
                    x = original
                    if mode == "augment" and j >= len(ids):
                        rng = random.Random(f"{seed}/{key}/{j}")
                        for _ in range(128):
                            x = translated(original, rng)
                            if hash_bytes(x) not in used | heldout:
                                break
                        else:
                            raise ValueError(f"No new lossless mask for {key}")
                    pixels = hash_bytes(x)
                    require(pixels not in heldout, "Evaluation leak")
                    used.add(pixels)
                    name = f"{len(records):05d}.png"
                    target = folder / name
                    Image.fromarray(x.astype("uint8") * 255).convert("RGB").save(target)
                    records.append(dict(file_name=name, text=g["prompt"]))
                    index.append(
                        dict(group=key, source=idx, file=name, sha=digest(target), pixels=pixels)
                    )
            meta = folder / "metadata.jsonl"
            meta.write_text("".join(json.dumps(r) + "\n" for r in records))
            atomic_json(stage / (mode + ".json"), dict(metadata=digest(meta), rows=index))
            print(mode, len(records), "distinct", len(set(r["pixels"] for r in index)))
        atomic_json(
            stage / "manifest.json",
            dict(
                dataset=spec,
                seed=seed,
                per_class=per_class,
                groups=groups,
                rows=rows,
                reference=digest(stage / "reference.npy"),
                targets={m: digest(stage / (m + ".json")) for m in ("repeat", "augment")},
            ),
        )
    print(len(groups), "types", sum(len(g["support"]) for g in groups.values()), "source masks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dataset", default="mvtec")
    p.add_argument("--categories", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int)
    p.add_argument("--seed", type=int, default=23)
    prompts = p.add_mutually_exclusive_group()
    prompts.add_argument(
        "--plain-prompts", action="store_true", help="Disable built-in shape descriptions"
    )
    prompts.add_argument(
        "--descriptions",
        type=Path,
        help="Optional training-only shape descriptions keyed by category/defect",
    )
    build(**vars(p.parse_args()))
