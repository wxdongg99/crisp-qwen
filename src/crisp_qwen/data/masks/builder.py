"""Build a new, auditable mask bank from generated masks. Never borrow real annotations."""

import argparse
import csv
import hashlib
import io
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from crisp_qwen.data.adapters.anomalydiffusion import (
    binary,
    images,
    labels_for,
    mask_folder,
    resize,
    EXTENSIONS,
)
from crisp_qwen.data.spec import profile
from crisp_qwen.core.io import atomic_json, require, staged_dir
from crisp_qwen.core.hashing import hash_bytes


def candidates(folder, archive, key):
    for p in images(folder):
        yield "main", str(p), p.suffix, p.read_bytes()
    if archive:
        prefix = "generated_mask/" + key + "/"
        names = [
            p
            for p in archive.namelist()
            if p.startswith(prefix)
            and Path(p).suffix.lower() in EXTENSIONS
            and Path(p).stem.isdecimal()
            and Path(p).parent.as_posix() == prefix.rstrip("/")
        ]
        for name in sorted(names, key=lambda x: (int(Path(x).stem), x)):
            yield "zip", name, Path(name).suffix, archive.read(name)


def build(args):
    spec = profile(args.dataset)
    require(0 < args.samples and 0 < args.min_mask_area < 256**2, "Invalid mask budget")
    stats = {}
    skipped = {}
    with staged_dir(args.out) as out, (
        zipfile.ZipFile(args.supplement_zip) if args.supplement_zip else nullcontext()
    ) as archive:
        with (out / "provenance.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["dataset", "category", "label", "slot", "origin", "bank", "sha", "pixels", "area"]
            )
            for directory in sorted(args.root.iterdir()):
                if not (directory / "test").is_dir():
                    continue
                c = directory.name
                bank = args.masks
                if args.preferred and (args.preferred / c).is_dir():
                    bank = args.preferred
                for label in labels_for(spec, args.root, c, None):
                    key = f"{c}/{label}"
                    n = len(images(directory / "test" / label))
                    if n < spec["splits"]["train_divisor"] and args.skip_unsupported:
                        skipped[key] = n
                        continue
                    require(
                        n >= spec["splits"]["train_divisor"], f"Insufficient training examples for {key}"
                    )
                    source = mask_folder(bank, spec, c) / label
                    folder = out / key
                    folder.mkdir(parents=True)
                    count = extra = invalid = 0
                    seen = set()
                    for kind, origin, suffix, content in candidates(source, archive, key):
                        mask = (
                            np.asarray(
                                resize(
                                    binary(io.BytesIO(content), allow_empty=True),
                                    spec["resize"],
                                    mask=True,
                                )
                            )
                            > 0
                        )
                        pixels = hash_bytes(mask)
                        area = int(mask.sum())
                        if area < args.min_mask_area or area == mask.size:
                            invalid += 1
                            continue
                        if kind == "zip" and pixels in seen:
                            continue
                        name = f"{count:04d}{suffix.lower()}"
                        (folder / name).write_bytes(content)
                        writer.writerow(
                            [
                                spec["name"],
                                c,
                                label,
                                name,
                                origin,
                                kind,
                                hashlib.sha256(content).hexdigest(),
                                pixels,
                                area,
                            ]
                        )
                        seen.add(pixels)
                        count += 1
                        extra += int(kind == "zip")
                        if count == args.samples:
                            break
                    require(count == args.samples, f"Only {count} usable masks for {key}")
                    stats[key] = dict(
                        files=count, distinct=len(seen), supplements=extra, rejected=invalid
                    )
        require(stats, "No usable products")
        atomic_json(
            out / "inventory.json",
            dict(
                skipped=skipped,
                labels=stats,
                minimum=args.min_mask_area,
                supplement=str(args.supplement_zip) if archive else None,
            ),
        )
    print(len(stats), "classes", len(skipped), "excluded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    for name in ("root", "masks", "out", "preferred", "supplement-zip"):
        parser.add_argument("--" + name, type=Path, required=name in ("root", "masks", "out"))
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--min-mask-area", type=int, default=1)
    parser.add_argument("--skip-unsupported", action="store_true")
    build(parser.parse_args())
