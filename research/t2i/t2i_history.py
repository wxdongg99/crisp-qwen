"""Score the on-disk mask pool and the historical Img2Img slots with the same references."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from research.t2i.t2i_masks import describe, reference_data
from crisp_qwen.data.adapters.anomalydiffusion import binary, images, resize
from crisp_qwen.data.spec import component
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest, hash_bytes


def historical(panel, masks, pairs, count, dest):
    require(count > 0, "Expected a positive number of slots")
    meta, ref, bank, real = reference_data(panel)
    exact = {r["pixels"] for r in meta["rows"] if r["role"] == "support"}
    raw, archive = [], []
    for key in bank:
        cat, label = map(component, key.split("/"))
        folder = pairs / cat / label / "data"
        slots = read(folder / "manifest.json")
        files = images(masks / cat / label)
        require(min(len(files), len(slots)) >= count, f"Not enough masks for {key}")
        inventory = {}
        for i, path in enumerate(files):
            mask = (
                np.asarray(resize(binary(path, allow_empty=True), meta["dataset"]["resize"], mask=True))
                > 0
            )
            require(mask.shape == ref.shape[1:], "Resolution mismatch")
            sha = hash_bytes(mask)
            row = dict(
                group=key,
                index=i,
                source=path.name,
                pixels=sha,
                exact=sha in exact,
                **describe(mask, key, bank),
            )
            raw.append(row)
            inventory[path.name] = (digest(path), row)
        for i, r in enumerate(slots):
            require(
                r["number"] == i
                and r["category"] == cat
                and r["label"] == label
                and r["mask"] in inventory,
                "Changed slot",
            )
            sha, row = inventory[r["mask"]]
            with Image.open(folder / "pairs" / component(r["key"]) / "mask.png") as im:
                require(
                    sha == r["mask_file_sha"]
                    and hash_bytes(np.asarray(im) > 0) == row["pixels"] == r["mask_sha"],
                    "Historical masks changed",
                )
            archive.append(dict(row, index=i))
        print(key, len(files), len(slots), flush=True)
    with staged_dir(dest) as out:
        for name, records in [("crisp_raw", raw), ("crisp_archive", archive)]:
            root = out / name
            root.mkdir()
            subset = [r for r in records if r["index"] < count]
            write_csv(root / "real.csv", real)
            write_csv(root / "per_mask.csv", subset)
            write_csv(root / "full.csv", records)
            atomic_json(
                root / "verified.json",
                dict(
                    count=len(subset),
                    all=len(records),
                    reference=meta["reference"],
                    valid=sum(r["usable"] for r in subset),
                    all_valid=sum(r["usable"] for r in records),
                    seeded=False,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "masks", "pairs", "dest"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument(
        "--count",
        required=True,
        type=int,
        help="Use the first N entries of each class for the main panel",
    )
    historical(**vars(p.parse_args()))
