"""Bind the first jointly valid draws from two T2I checkpoints to fixed Img2Img slots."""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from research.t2i.t2i_mask_render import binarize, valid
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.images import fingerprint, mark
from crisp_qwen.generation.qwen.vae import FIX_SHA

ARMS = ("A", "B")


def joint_slots(left, right, seed, offset):
    require(len(left) == len(right) > 0, "Unpaired masks")
    keep = []
    for i, (x, y) in enumerate(zip(left, right)):
        expect = seed + offset + i
        require(x["seed"] == y["seed"] == expect and x["index"] == y["index"] == i, "Unpaired seed")
        if x["valid"] and y["valid"]:
            keep.append(dict(offset=offset, index=i, seed=expect))
    return keep


def validate_bitmap(raw, image, row):
    mask = binarize(raw)
    require(
        np.array_equal(np.asarray(image), mask.astype(np.uint8) * 255)
        and hash_bytes(mask) == row["pixels"]
        and int(mask.sum()) == row["area"]
        and valid(mask) == row["valid"],
        "T2I candidate does not reproduce the recorded bitmap or validity",
    )
    return mask


def candidates(folder, key, arm, plan, offset, count, audit):
    cfg = plan["mask"]
    spec = read(folder / "result.json")
    require(
        spec["manifest"] == plan["panel"]
        and spec["group"] == key
        and spec["arm"] == arm
        and spec["weight"] == plan["groups"][key]["weights"][arm]
        and spec["count"] == len(spec["rows"]) == count
        and spec["seed"] == cfg["seed"] + offset
        and spec["vae"]["weights_sha"] == FIX_SHA
        and spec["size"] == 256
        and all(spec[field] == cfg[field] for field in ("batch", "steps", "cfg")),
        "Changed T2I run",
    )
    for i, r in enumerate(spec["rows"]):
        require(r["group"] == key, "Unexpected class")
        if audit:
            raw, mask = (folder / part / key / f"{i:04d}.png" for part in ("raw", "mask"))
            require(digest(raw) == r["raw_sha"] and digest(mask) == r["mask_sha"], "Changed candidate")
            with Image.open(raw) as src, Image.open(mask) as result:
                require(src.size == (spec["size"],) * 2, "Resolution mismatch")
                validate_bitmap(src, result, r)
    return spec["rows"]


def selection(root, key, plan, audit):
    """Rebuild the selection from attempted samples, including unused reserve draws."""
    folder = root / "masks" / key
    result = read(folder / "selected.json")
    cfg = plan["mask"]
    goal = cfg["count"]
    require(result["group"] == key and result["plan"] == digest(root / "protocol.json"), "Changed plan")
    offset, keep, records = 0, [], {}
    for info in result["rounds"]:
        count = goal if not offset else cfg["reserve"]
        require(
            len(keep) < goal and info["offset"] == offset and info["count"] == count, "Invalid reserve"
        )
        records[offset] = {
            a: candidates(folder / f"{offset:04d}" / a, key, a, plan, offset, count, audit) for a in ARMS
        }
        left, right = (records[offset][a] for a in ARMS)
        keep.extend(joint_slots(left, right, cfg["seed"], offset))
        valid_counts = {a: sum(x["valid"] for x in v) for a, v in records[offset].items()}
        require(info["passed"] == valid_counts and info["joint"] == len(keep), "Invalid summary")
        offset += count
    require(len(keep) >= goal and result["selected"] == keep[:goal], "Not the first jointly valid seeds")
    return keep[:goal], records


def edit_row(base, mask_file, row, info, seed, output, compact):
    require(digest(mask_file) == info["mask_sha"], "Changed T2I mask")
    with Image.open(mask_file) as im:
        m = np.asarray(im) > 0
    require(hash_bytes(m) == info["pixels"] and valid(m) and m.sum() == info["area"], "Bad region")
    with Image.open(base) as im:
        require(fingerprint(im) == row["base_sha"], "Base image mismatch")
        guide = mark(im, m)
    folder = output / "pairs" / row["key"]
    folder.mkdir(parents=True)
    guide.save(folder / "guide.png", compress_level=1)
    if not compact:
        os.link(base, folder / "base.png")
        os.link(mask_file, folder / "mask.png")
    common = {
        f: row[f]
        for f in (
            "key",
            "category",
            "label",
            "number",
            "base",
            "base_mode",
            "seed",
            "caption",
            "base_sha",
            "base_file_sha",
        )
    }
    return dict(
        **common,
        mask=f"{seed}.png",
        mask_seed=seed,
        mask_sha=info["pixels"],
        mask_file_sha=info["mask_sha"],
        area=info["area"],
        guide_sha=fingerprint(guide),
    )


def bind(root, previous, key, compact=False):
    p = read(root / "protocol.json")
    spec = p["groups"][key]
    source = previous / "inputs" / key / "data"
    deploy = previous / "deploy" / key
    cfg = read(deploy / "config.json")
    step = deploy / f"step-{p['edit']['weights']:05d}"
    unit = read(source / "unit.json")
    require(
        digest(source / "manifest.json") == spec["pairs_sha"]
        and digest(source / "unit.json") == spec["unit_sha"],
        "Wrong source slots",
    )
    require(
        cfg["unit"] == unit
        and cfg["vae"]["weights_sha"] == FIX_SHA
        and cfg["steps"] == p["edit"]["weights"]
        and digest(step / "pytorch_lora_weights.safetensors")
        == spec["img_sha"]
        == read(step / "validation.json")["adapter_sha"],
        "Wrong editor",
    )
    rows = read(source / "manifest.json")
    keep, records = selection(root, key, p, not compact)
    require(len(rows) == len(keep), "Wrong number of edit slots")
    out = root / "conditions" / key
    with staged_dir(out) as stage:
        for arm in ARMS:
            dest = stage / arm
            dest.mkdir()
            shutil.copyfile(source / "unit.json", dest / "unit.json")
            bound = []
            for i, (r, slot) in enumerate(zip(rows, keep)):
                require(
                    (r["category"] + "/" + r["label"], r["number"], r["seed"], r["caption"])
                    == (key, i, unit["seed"] + i, unit["caption"]),
                    "Changed edit order, seed or prompt",
                )
                j, n = slot["offset"], slot["index"]
                f = root / "masks" / key / f"{j:04d}" / arm / "mask" / key / f"{n:04d}.png"
                b = root / "inputs/bases" / (r["base_sha"] + ".png")
                bound.append(edit_row(b, f, r, records[j][arm][n], slot["seed"], dest, compact))
            atomic_json(dest / "manifest.json", bound)
            print(key, arm, len(bound), digest(dest / "manifest.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("group")
    cli.add_argument(
        "--compact",
        action="store_true",
        help="On a render worker, only materialize guides. Audit all raw candidates on the collecting host.",
    )
    a = cli.parse_args()
    bind(a.root, a.previous, a.group, a.compact)
