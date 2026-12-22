"""Shared, ordered filtering. Never infer thresholds from validation or test masks."""

import math
from statistics import median
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.core.io import require

RULE = "train-median-tenth-v1"
MODES = ("strict", "valid", "cycle")


def minimum(value):
    if value == "auto":
        return value
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    require(
        type(value) is int and 1 <= value < SIZE**2,
        "Expected a positive mask area below canvas size or auto",
    )
    return value


def threshold(value, training_areas):
    value = minimum(value)
    if value != "auto":
        return value
    areas = list(training_areas)
    require(areas and min(areas) > 0, "Auto mask filtering requires nonempty training annotations")
    return max(1, math.ceil(median(areas) / 10))


def select(stream, count, mode, limit):
    """Consume only up to the requested count. Preserve input order, including repeated primary files."""
    require(mode in MODES and count > 0 and minimum(limit) != "auto", "Invalid mask policy")
    chosen, skipped = [], []
    for name, area, record in stream:
        if not limit <= area < SIZE**2:
            require(
                mode != "strict",
                f"Empty, full or undersized mask: {name} ({area} pixels, minimum {limit}). Choose valid or cycle to skip.",
            )
            skipped.append(name)
            continue
        chosen.append(record)
        if len(chosen) == count:
            break
    require(
        chosen and (len(chosen) == count or mode == "cycle"),
        f"Only {len(chosen)} valid masks for {count} conditions",
    )
    return [chosen[i % len(chosen)] for i in range(count)], dict(
        policy=mode,
        invalid=skipped,
        distinct_files=len(chosen),
        reused=count - len(chosen),
        minimum=limit,
    )
