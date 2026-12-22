"""Fail before scoring if any standard background, sample ID, mask or source pixel changed."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.data.zju.normals import POOL, QUALITY, verify
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.data.zju.bank import validate_rotation
from crisp_qwen.core.images import fingerprint
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.data.zju.sets import GeneratedSet, fabric


def check(data, native, small, source=None, control=None):
    count = verify(native, small)
    pool = {}
    for path in (small / POOL).iterdir():
        with Image.open(path) as im:
            pool[path.name] = (digest(path), fingerprint(im))
    index = data / "manifest.json"
    rows = read(index)
    counts = Counter(r["base"] for r in rows)
    require(
        set(counts) == pool.keys() and validate_rotation(rows, len(rows) // len(CLASSES)) == "mixed",
        "Noncanonical pool",
    )
    meta = dict(
        quality=None if next(iter(pool)).lower().endswith(".png") else QUALITY,
        normals=count,
        manifest_sha=digest(index),
        rows=len(rows),
        uses=dict(counts),
    )
    if source:
        cohort = GeneratedSet(source)
        require(
            cohort.meta["input_sha"] == meta["manifest_sha"] and len(cohort.rows) == len(rows),
            "Mixed input manifests",
        )
        require(
            cohort.meta["source"]["base_policy"] == "standard", "Expected standardized negative pixels"
        )
        meta.update(name=cohort.name, set_sha=cohort.sha)
    if control:
        base = np.load(control, mmap_mode="r", allow_pickle=False)
        require(len(base) == len(rows), "Invalid classifier control size")
        meta["control_sha"] = digest(control)
    signature = hashlib.sha256()
    for i, r in enumerate(rows):
        key = r["key"]
        require(pool[r["base"]] == (r["base_file_sha"], r["base_sha"]), key)
        pair = data / "pairs" / key
        with Image.open(pair / "base.png") as im:
            require(fingerprint(im) == r["base_sha"], key)
        with Image.open(pair / "mask.png") as im:
            require(hash_bytes(np.asarray(im.convert("L")) > 0) == r["mask_sha"], key)
        if source:
            item = cohort.rows[i]
            require(
                all(
                    item[k] == r[k]
                    for k in (
                        "key",
                        "label",
                        "number",
                        "base",
                        "base_pattern",
                        "base_file_sha",
                        "mask_sha",
                        "base_sha",
                    )
                ),
                key,
            )
            require(item["source_base_sha"] == r["base_sha"], f"Source was recompressed at {key}")
            folder = fabric(cohort.path, item, cohort.name)
            filename = f"{r['number']}.png"
            for part, file in (("ori", "base.png"), ("mask", "mask.png")):
                require(digest(folder / part / filename) == digest(pair / file), key)
        if control:
            require(hash_bytes(base[i]) == r["base_sha"], f"Classifier base mismatch at {key}")
        signature.update(f"{key} {r['base_sha']} {r['mask_sha']}\n".encode())
    return dict(meta, paired_sha=signature.hexdigest(), pixel_differences=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "small", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--set", dest="source", type=Path)
    parser.add_argument("--control", type=Path, help="Optional classifier inputs/base.npy")
    args = vars(parser.parse_args())
    output = args.pop("output")
    receipt = check(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, receipt)
    print(receipt)
