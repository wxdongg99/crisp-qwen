"""Frozen normal-pool order and pairing checks."""

from collections import Counter
from pathlib import Path
from crisp_qwen.data.zju.cohort_ids import NORMALS_PER_PATTERN, NORMAL_POOL, CLASSES
from crisp_qwen.data.zju.protocol import bank_plan


def base_rotation(owners, mode="mixed"):
    """Match CRISP normal_image_paths: numeric filename first, path breaks ties."""
    if mode not in ("mixed", "matched"):
        raise ValueError(f"Unknown normal pool mode: {mode}")
    if Counter(owners.values()) != {label: NORMALS_PER_PATTERN for label in CLASSES}:
        raise ValueError("Expected 16 normals, four for each fabric")

    def order(name):
        stem = Path(name).stem
        return (0, int(stem), name) if stem.isdigit() else (1, stem, name)

    names = sorted(owners, key=order)
    return {label: [n for n in names if mode == "mixed" or owners[n] == label] for label in CLASSES}


def validate_rotation(rows, ids_per_pattern=None):
    """Check every assignment, including class balance within each individual base."""
    if ids_per_pattern is None:
        ids_per_pattern = bank_plan()["ids_per_pattern"]
    modes = {r.get("base_mode", "matched") for r in rows}
    if len(modes) != 1 or len(rows) != len(CLASSES) * ids_per_pattern:
        raise ValueError("Expected one complete normal pool policy")
    mode = modes.pop()
    owners = {}
    pixels = {}
    seen = set()
    for r in rows:
        name = r["base"]
        label = r["label"]
        slot = (label, r["number"])
        if label not in CLASSES or not 0 <= r["number"] < ids_per_pattern or slot in seen:
            raise ValueError(f"Invalid mask index: {slot}")
        seen.add(slot)
        owner = r.get("base_pattern", label)
        if (
            owners.setdefault(name, owner) != owner
            or pixels.setdefault(name, r["base_sha"]) != r["base_sha"]
        ):
            raise ValueError(f"Inconsistent normal metadata: {name}")
    pools = base_rotation(owners, mode)
    if len(set(pixels.values())) != NORMAL_POOL:
        raise ValueError("Expected 16 distinct normal images")
    for r in rows:
        pool = pools[r["label"]]
        if pool[r["number"] % len(pool)] != r["base"]:
            raise ValueError(f"Wrong {mode} rotation for {r['label']}/{r['number']}")
    return mode
