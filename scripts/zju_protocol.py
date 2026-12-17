"""ZJU cohort definitions and derived budgets for new and historical run protocols."""

import math
import random
from pathlib import Path

import numpy as np

from zju_common import digest, read, require

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SIZE = 256
IMAGE_SIZE = (SIZE, SIZE)
GRID = SIZE // 16
TARGET_TOKENS = GRID * GRID
GUIDE_SLOTS = TARGET_TOKENS // 4
LATENT_CHANNELS = 64
TAIL_COUNT = 2
CLASSES = [f"pattern{i}" for i in range(16, 20)]
SPLITS = {"train": range(1, 7), "val": range(7, 10), "holdout": range(10, 19)}
REAL_IDS = {f"{label}_{i:03}": split for label in CLASSES for split, ids in SPLITS.items() for i in ids}
TRAIN = len(CLASSES) * len(SPLITS["train"])
VALIDATION = len(CLASSES) * len(SPLITS["val"])
HOLDOUT = len(CLASSES) * len(SPLITS["holdout"])
NORMALS_PER_PATTERN = 4
NORMAL_POOL = NORMALS_PER_PATTERN * len(CLASSES)
RENDER_SEEDS = (42, 43)
PILOT_RENDER_STEPS = 40
DEFAULT_BANK = CONFIGS / "zju_cfg345.json"
PRIMARY_LOCALIZATION = ("macro_ap", "small_ap", "pro")
SMALL_AREA = 0.2


def positive(value, name):
    require(type(value) is int and value > 0, f"Expected a positive integer for {name}")
    return value


def _derived(plan, **values):
    # Older signed protocol files carry redundant fields. Validate them, never rewrite them.
    for key, expected in values.items():
        require(key not in plan or plan[key] == expected, f"Inconsistent {key}, expected {expected}")
    return {**plan, **values}


def _budget(raw, rows, batch, milestone_key, step_key):
    epochs = positive(raw["epochs"], "epochs")
    require(rows % batch == 0, "Batch size does not divide the training set")
    require(
        raw["optimizer"] == "Adam" and math.isfinite(raw["lr"]) and raw["lr"] > 0, "Invalid Adam settings"
    )
    require(0 < raw["gamma"] <= 1, "Invalid learning rate decay")
    require(raw["seeds"] and len(set(raw["seeds"])) == len(raw["seeds"]), "Invalid seed list")
    if "lr_drop_fractions" in raw:
        fractions = raw["lr_drop_fractions"]
        require(milestone_key not in raw and all(0 < f < 1 for f in fractions), "Invalid LR fractions")
        milestones = sorted({int(epochs * f) for f in fractions} - {0})
    else:
        milestones = raw[milestone_key]
        require(all(type(m) is int and 0 < m < epochs for m in milestones), "Invalid LR milestone")
    per_epoch = rows // batch
    return _derived(raw, steps=epochs * per_epoch, **{step_key: per_epoch, milestone_key: milestones})


CLASSIFIER_SELECTIONS = ("best_test", "final")


def classification_selection(raw):
    mode = raw.get("selection", "final")
    # Signed historical protocols described the final-only rule in prose.
    if isinstance(mode, str) and mode.startswith("final only"):
        return "final"
    require(mode in CLASSIFIER_SELECTIONS, "Invalid classifier checkpoint selection")
    return mode


def classification_plan(raw, rows):
    require(raw["classes"] == CLASSES, "Invalid classifier cohort")
    raw = dict(raw, selection=classification_selection(raw))
    require(raw["methods"] and len(set(raw["methods"])) == len(raw["methods"]), "Invalid methods")
    require(
        all(
            m == "base"
            or (m.startswith("cfg-") and m[4:].isdigit())
            or (
                raw.get("set_manifest_sha")
                and m == raw.get("set_name")
                and Path(m).name == m
                and m not in (".", "..")
            )
            for m in raw["methods"]
        ),
        "Invalid method",
    )
    require(positive(rows, "input_rows") % len(CLASSES) == 0, "Class bank must be balanced")
    save_every = positive(raw.get("save_every", 5), "save_every")
    require(math.isfinite(raw["weight_decay"]) and raw["weight_decay"] >= 0, "Invalid weight decay")
    plan = _budget(
        raw,
        rows * positive(raw["repeat"], "repeat"),
        positive(raw["batch_size"], "batch_size"),
        "milestones",
        "steps_per_epoch",
    )
    return _derived(plan, input_rows=rows, ids_per_pattern=rows // len(CLASSES), save_every=save_every)


def classifier_run(root):
    raw = read(root / "protocol.json")
    inputs = read(root / "inputs/manifest.json")
    require(
        inputs["protocol_sha"] == digest(root / "protocol.json"),
        "Protocol changed after input preparation",
    )
    cached = inputs["methods"]
    require(set(raw["methods"]) == set(cached), "Cached methods do not match protocol")
    sizes = {entry["rows"] for entry in cached.values()}
    require(len(sizes) == 1, "Methods must use the same number of images")
    return classification_plan(raw, sizes.pop())


def check_classifier_cohort(plan, hashes):
    reference = plan.get("classifier_test")
    if reference is not None:
        require(
            sorted(hashes[:HOLDOUT]) == reference["holdout"]
            and sorted(hashes[HOLDOUT:]) == reference["normal"],
            "Detector and classifier test cohorts disagree",
        )


def detector_plan(raw, positives=None):
    if positives is None:
        require(raw["patterns"] == CLASSES, "Unexpected bank labels")
        require(
            raw["scales"]
            and len(set(raw["scales"])) == len(raw["scales"])
            and (
                bool(raw.get("set_manifest_sha")) or all(type(s) is int and s > 1 for s in raw["scales"])
            ),
            "Expected unique integer CFG scales above one",
        )
        positives = len(CLASSES) * positive(raw["ids_per_pattern"], "ids_per_pattern")
    batch = positive(raw["batch_size"], "batch_size")
    require(batch % 2 == 0, "Each positive needs a matched base")
    plan = _budget(
        raw, positive(positives, "positive count"), batch // 2, "lr_milestones", "updates_per_epoch"
    )
    return _derived(plan, positives=positives, positives_per_batch=batch // 2)


def bank_plan(path=DEFAULT_BANK):
    raw = read(path)
    if "set_manifest_sha" in raw:
        return detector_plan(raw)
    # Legacy bank protocols described the renderer in prose only.
    # This fallback belongs only to v1 metadata, never to a newly edited template.
    defaults = read(CONFIGS / "legacy_render.json") if "updates_per_epoch" in raw else {}
    if defaults:
        raw.setdefault("reference", defaults["reference"])
    for key in ("render_steps", "render_batch", "generator_step", "preview_per_pattern"):
        if key not in raw:
            require("updates_per_epoch" in raw, f"Missing {key}")
            raw[key] = defaults[key]
        positive(raw[key], key)
    require(raw["preview_per_pattern"] <= raw["ids_per_pattern"], "Preview larger than bank")
    return detector_plan(raw)


def learning_rate(plan, epoch):
    drops = plan["milestones"] if "milestones" in plan else plan["lr_milestones"]
    return plan["lr"] * plan["gamma"] ** sum(epoch >= m for m in drops)


def make_schedule(n, epochs, seed, positives_per_batch=None):
    """Each epoch visits all positive IDs once, independently of the selected CFG."""
    size = bank_plan()["positives_per_batch"] if positives_per_batch is None else positives_per_batch
    require(n % size == 0, "Incomplete positive batch")
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        ids = list(range(n))
        rng.shuffle(ids)
        orders.append(ids)
    return np.asarray(orders, dtype=np.int64).reshape(epochs, n // size, size)
