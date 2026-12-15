"""Index local generated ZJU masks 0..499 and pair each with a clean same-pattern base."""

import argparse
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


def sample_preview(rows, count):
    """Sample by area rank before generating, balancing the four normal bases."""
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
    pool = sorted((args.small / "fabric/train/good/all").glob("*.jpg"))
    candidates = []
    previews = []
    for label in CLASSES:
        ids = json.loads((args.raw / f"ImageSets/Patterns/{label}.json").read_text())["normal"]["train"]
        bases = [f for f in pool if f.stem in ids]
        if len(bases) != 4:
            raise ValueError(f"{label}: expected 4 matching normal images")
        rows = []
        for i in range(500):
            mask_path = args.masks / "fabric" / label / f"{i}.jpg"
            normal = bases[i % 4]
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
                    base=normal.name,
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
    p.add_argument("--preview", type=int, default=8, help="Number of area-stratified samples per fabric")
    build(p.parse_args())
