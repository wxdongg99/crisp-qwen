"""Route ZJU by target pattern, retaining the original cache indices and random streams."""

import hashlib
import json

import torch

from crisp_qwen.data.spec import ZJU_PANEL
from crisp_qwen.generation.qwen.augment import (
    CRISP_V2,
    DYNAMIC,
    DEFAULT_PROBABILITY,
    LEGACY,
    MODES,
    crisp_plan,
)
from crisp_qwen.core.io import require
from crisp_qwen.generation.qwen.views import make_order
from crisp_qwen.data.zju.cohort_ids import CLASSES


def matches(row, pattern):
    return pattern is None or row["key"].split("_", 1)[0] == pattern


def training_schedule(
    rows,
    views,
    steps,
    seed,
    pattern=None,
    *,
    panel=ZJU_PANEL,
    augmentation=LEGACY,
    augment_probability=DEFAULT_PROBABILITY,
):
    require(pattern is None or pattern in CLASSES, "Unknown target pattern")
    # A full mixed cycle has an equal number of examples of every pattern.
    n = len(panel.train)
    count = steps if pattern is None else panel.visits(steps)
    require(augmentation in MODES, "Unknown augmentation")
    order = make_order(n, views, count, seed)
    if augmentation in DYNAMIC:
        slots, order = crisp_plan(order, views, seed, augment_probability, sources=n)
        require(len(slots) <= len(rows) - len(panel.val), "Training exceeds the cached augmentation plan")
        if augmentation == CRISP_V2:
            # A lower-probability run uses a subset of the same visits, indexed by source_step.
            by_step = {row["view"]: i for i, row in enumerate(rows[n : -len(panel.val)], n)}
            indices = [by_step.get(step, -1) if step else src for src, step in slots]
            require(
                all(i >= 0 and rows[i]["key"] == rows[src]["key"] for i, (src, _) in zip(indices, slots)),
                "Missing or mismatched per-step view",
            )
            order = [indices[i] for i in order]
        else:
            require(
                all(rows[i]["view"] == step for i, (_, step) in enumerate(slots)),
                "Wrong augmentation seed or order",
            )
    times = torch.randint(1000, (count,), generator=torch.Generator().manual_seed(seed + 1)).tolist()
    selected = [j for j, idx in enumerate(order) if matches(rows[idx], pattern)][:steps]
    require(
        len(selected) == steps and all(rows[order[j]]["split"] == "train" for j in selected),
        "Invalid split",
    )
    return [order[j] for j in selected], [times[j] for j in selected], selected


def validation_rows(rows, pattern=None, *, panel=ZJU_PANEL):
    require(pattern is None or pattern in CLASSES, "Unknown validation pattern")
    tail = rows[-len(panel.val) :]
    require(
        len(tail) == len(panel.val) and all(row["split"] == "val" for row in tail),
        "Invalid validation split",
    )
    selected = [(v, row) for v, row in enumerate(tail) if matches(row, pattern)]
    expected = [key for key in panel.val if pattern is None or key.startswith(pattern + "_")]
    require([row["key"] for _, row in selected] == expected, "Unexpected validation IDs")
    return selected


def schedule_sha(order, times, stream, pattern):
    fields = [order, times] if pattern is None else [order, times, stream]
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def pattern_batches(rows, batch_size, routed, *, unit=None):
    """Select adapters by target label, never by the source of a mixed background."""
    grouped = {label: [] for label in CLASSES} if routed else {None: []}
    require(batch_size > 0, "Invalid batch size")
    for row in rows:
        label = row["label"]
        if unit is not None:
            require(
                not routed
                and label == unit["label"]
                and row["key"].startswith(label + "_")
                and row["caption"] == unit["caption"],
                "Mismatched defect or prompt",
            )
        else:
            require(label in CLASSES and matches(row, label), "Target label disagrees with sample ID")
        grouped[label if routed else None].append(row)
    for label, group in grouped.items():
        for i in range(0, len(group), batch_size):
            yield label, group[i : i + batch_size]
