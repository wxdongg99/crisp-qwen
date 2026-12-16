"""Pair ZJU masks 0..499 with the shared CRISP normal pool or the legacy per-pattern pools."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from zju_pairs import CLASSES, fingerprint, mark, prompt_for


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_mask(image):
    x = np.asarray(image.convert("L"))
    region = x >= 128 if x.max() > 1 else x > 0
    if region.shape != (256, 256) or not region.any() or region.all():
        raise ValueError("Expected a nonempty, non-full 256px generated mask")
    return region


def normal_owners(small, raw):
    """Use normal.train only to identify the origin of each local normal image."""
    pool = small / "fabric/train/good/all"
    ids = {
        label: set(json.loads((raw / f"ImageSets/Patterns/{label}.json").read_text())["normal"]["train"])
        for label in CLASSES
    }
    owners = {}
    for f in pool.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        source = [label for label in CLASSES if f.stem in ids[label]]
        if len(source) != 1:
            raise ValueError(f"Unrecognized or ambiguous normal.train ID: {f}")
        owners[str(f.relative_to(pool))] = source[0]
    return owners


def base_rotation(owners, mode="mixed"):
    """Match CRISP normal_image_paths: numeric filename first, path breaks ties."""
    if mode not in ("mixed", "matched"):
        raise ValueError(f"Unknown normal pool mode: {mode}")
    if Counter(owners.values()) != {label: 4 for label in CLASSES}:
        raise ValueError("Expected 16 normals, four for each fabric")

    def order(name):
        stem = Path(name).stem
        return (0, int(stem), name) if stem.isdigit() else (1, stem, name)

    names = sorted(owners, key=order)
    return {label: [n for n in names if mode == "mixed" or owners[n] == label] for label in CLASSES}


def validate_rotation(rows):
    """Check every assignment, including class balance within each individual base."""
    modes = {r.get("base_mode", "matched") for r in rows}
    if len(modes) != 1 or len(rows) != 2000:
        raise ValueError("Expected one complete 2,000-condition normal pool policy")
    mode = modes.pop()
    owners = {}
    pixels = {}
    seen = set()
    for r in rows:
        name = r["base"]
        label = r["label"]
        slot = (label, r["number"])
        if label not in CLASSES or not 0 <= r["number"] < 500 or slot in seen:
            raise ValueError(f"Invalid mask index: {slot}")
        seen.add(slot)
        owner = r.get("base_pattern", label)
        if (
            owners.setdefault(name, owner) != owner
            or pixels.setdefault(name, r["base_sha"]) != r["base_sha"]
        ):
            raise ValueError(f"Inconsistent normal metadata: {name}")
    pools = base_rotation(owners, mode)
    if len(set(pixels.values())) != 16:
        raise ValueError("Expected 16 distinct normal images")
    for r in rows:
        pool = pools[r["label"]]
        if pool[r["number"] % len(pool)] != r["base"]:
            raise ValueError(f"Wrong {mode} rotation for {r['label']}/{r['number']}")
    return mode


def sample_preview(rows, count):
    """Keep the original area-ranked preview IDs independent of the selected base policy."""
    ranked = sorted(rows, key=lambda r: (r["area"], r["number"]))
    used = set()
    chosen = []
    for i, rank in enumerate(np.linspace(0, len(rows) - 1, count)):
        candidates = [
            (abs(j - rank), j, r)
            for j, r in enumerate(ranked)
            if r["number"] % 4 == i % 4 and r["mask_sha"] not in used
        ]
        row = min(candidates)[-1]
        chosen.append(row)
        used.add(row["mask_sha"])
    return chosen


def build(args):
    data = args.out
    data.mkdir(parents=True)
    owners = normal_owners(args.small, args.raw)
    pools = base_rotation(owners, args.base_mode)
    candidates = []
    previews = []
    for label in CLASSES:
        bases = pools[label]
        rows = []
        for i in range(500):
            mask_path = args.masks / "fabric" / label / f"{i}.jpg"
            name = bases[i % len(bases)]
            normal = args.small / "fabric/train/good/all" / name
            m = decode_mask(Image.open(mask_path))
            base = Image.open(normal).convert("RGB")
            if base.size != (256, 256):
                raise ValueError(normal)
            key = f"{label}_{i:03d}"
            folder = data / "pairs" / key
            folder.mkdir(parents=True)
            Image.fromarray(m.astype("uint8") * 255).save(folder / "mask.png")
            base.save(folder / "base.png")
            guide = mark(base, m)
            guide.save(folder / "guide.png")
            rows.append(
                dict(
                    key=key,
                    label=label,
                    number=i,
                    base=name,
                    base_mode=args.base_mode,
                    base_pattern=owners[name],
                    mask=mask_path.name,
                    seed=420000 + int(label[-2:]) * 1000 + i,
                    area=int(m.sum()),
                    mask_file_sha=digest(mask_path),
                    base_file_sha=digest(normal),
                    mask_sha=hashlib.sha256(m.tobytes()).hexdigest(),
                    base_sha=fingerprint(base),
                    guide_sha=fingerprint(guide),
                    caption=prompt_for(label),
                )
            )
        subset = sample_preview(rows, args.preview)
        previews.append(subset)
        candidates.extend(rows)
        print(
            label,
            len(rows),
            len(set(r["mask_sha"] for r in rows)),
            [r["number"] for r in subset],
            flush=True,
        )
    validate_rotation(candidates)
    (data / "normal_pool.json").write_text(
        json.dumps(dict(mode=args.base_mode, pools=pools, owners=owners), indent=2)
    )
    selections = [r for group in zip(*previews) for r in group]
    (data / "manifest.json").write_text(json.dumps(candidates, indent=2) + "\n")
    (data / "preview.json").write_text(json.dumps(selections, indent=2) + "\n")
    print(
        "total",
        len(candidates),
        "preview",
        len(selections),
        "distinct binary masks",
        len(set(r["mask_sha"] for r in candidates)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("masks", "small", "raw", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--base-mode",
        choices=("mixed", "matched"),
        default="mixed",
        help="mixed cycles all 16 by mask number like LDM; matched selects four per pattern",
    )
    p.add_argument("--preview", type=int, default=8, help="Number of area-stratified samples per fabric")
    build(p.parse_args())
