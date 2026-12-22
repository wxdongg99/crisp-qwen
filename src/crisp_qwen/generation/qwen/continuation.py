"""Extend a completed, independent crisp-v2 LoRA into a separate, longer run."""

import json
from pathlib import Path

import torch

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require
from crisp_qwen.generation.qwen.batches import schedule_sha
from crisp_qwen.data.zju.cohort_ids import VALIDATION
from crisp_qwen.core.records import latest


def check_indices(bank, views, pattern, order, after):
    ids = bank["row_ids"]
    n = len(views["rows"])
    require(
        ids.dtype == torch.long
        and ids.ndim == 1
        and len(ids) > VALIDATION
        and 0 <= ids[0]
        and ids[-1] < n
        and (ids[1:] > ids[:-1]).all(),
        "Invalid continuation row indices",
    )
    require(
        all(len(bank[k]) == len(ids) for k in ("condition", "target", "prompt", "mask")),
        "Continuation bank and indices disagree",
    )
    needed = set(order[after:]) | set(range(n - VALIDATION, n))
    require(needed <= set(ids.tolist()), "Missing training or validation features")
    require(
        all(views["rows"][i]["key"].startswith(pattern + "_") for i in order[after:]),
        "Wrong source pattern",
    )


def parent_run(folder, config, views, streams, bank, provenance):
    """Validate the immutable parent before invoking the standard strict restore."""
    folder = Path(folder)
    old = read(folder / "config.json")
    previous = latest(folder)
    result = read(folder / "result.json")
    receipt = read(previous / "validation.json")
    k = old["steps"]
    require(
        old.get("tune") == "lora"
        and old.get("augmentation") == "crisp-v2"
        and old.get("pattern")
        and not old["smoke"]
        and 0 < k < config["steps"]
        and result["snapshot"] == previous.name == f"step-{k:05}"
        and result["validation_sha"] == digest(previous / "validation.json")
        and receipt["step"] == receipt["history_length"] == k,
        "Expected a complete independent crisp-v2 LoRA parent",
    )
    order, times, stream = streams
    expected = dict(
        config,
        steps=k,
        cache_sha=provenance["cache_sha"],
        views_sha=provenance["views_sha"],
        schedule_sha=schedule_sha(order[:k], times[:k], stream[:k], config["pattern"]),
    )
    require(old == expected, "Parent training options, schedule or source changed")
    require(
        provenance.get("pattern", old["pattern"]) == old["pattern"] and provenance["steps"] == k,
        "Continuation belongs to a different parent",
    )
    check_indices(bank, views, old["pattern"], order, k)
    history = previous / "train.jsonl"
    records = [json.loads(line) for line in history.read_text().splitlines()]
    require(
        len(records) == k
        and all(
            (row["step"], row["view"], row["index"], row["source_step"], row["key"])
            == (
                j + 1,
                order[j],
                times[j],
                stream[j] + 1,
                views["rows"][order[j]]["key"],
            )
            for j, row in enumerate(records)
        ),
        "Parent history does not match the extended plan",
    )
    identity = dict(
        provenance,
        state_sha=receipt["state_sha"],
        validation_sha=result["validation_sha"],
        history_sha=digest(history),
        parent_config_sha=digest(folder / "config.json"),
    )
    return old, identity


def frozen_prefix(root, views, model, vae):
    """Keep the full last shuffle cycle. A fabric can resume anywhere inside it."""
    from safetensors import safe_open
    from crisp_qwen.generation.qwen.views import validate_manifest
    from crisp_qwen.data.zju.cohort_ids import TRAIN

    old_path = root / "inputs/views.json"
    old = read(old_path)
    n = validate_manifest(old)
    total = validate_manifest(views)
    fields = (
        "augmentation",
        "seed",
        "views",
        "source_sha256",
        "config_sha256",
        "ckpt_step",
        "scale",
        "ldm_sources",
        "augment_probability",
    )
    require(
        all(old[k] == views[k] for k in fields)
        and old["augmentation"] == "crisp-v2"
        and old["augment_probability"] == 1
        and n >= 2 * TRAIN
        and n < total
        and n % 4 == 0
        and total % 4 == 0,
        "Require matching full-probability crisp-v2 banks",
    )
    require(
        old["rows"][:n] == views["rows"][:n] and old["rows"][n:] == views["rows"][total:],
        "Changed prefix or validation examples",
    )
    file = root / "features.safetensors"
    audit = read(root / "audit-runs.json")
    sha = digest(file)
    require(
        audit["cache_sha256"] == sha
        and set(audit["steps_per_arm"].values()) == {old["steps_per_pattern"]},
        "Need audited completed parents",
    )
    ids = list(range(TRAIN)) + list(range(n - TRAIN, n + VALIDATION))
    with safe_open(file, framework="pt") as cache:
        meta = cache.metadata()
        vae.check_cache(meta)
        require(
            meta["model"] == model
            and meta["views_sha"] == digest(old_path)
            and "parent" not in meta
            and "prompt" not in meta,
            "Changed parent model, bank type or manifest",
        )
        keep = {k: cache.get_tensor(k)[ids] for k in ("condition", "target", "mask", "prompt")}
        keep["img_mask"] = cache.get_tensor("img_mask").clone()
    source = dict(steps=old["steps_per_pattern"], views_sha=meta["views_sha"], cache_sha=sha)
    return n, keep, source


def splice(bank, keep, first, last):
    """Restore original features for clean, unfinished and validation rows."""
    from crisp_qwen.data.zju.cohort_ids import TRAIN

    require(torch.equal(bank["img_mask"], keep["img_mask"]), "Changed prompt layout")
    for k in ("condition", "target", "prompt", "mask"):
        a, b = keep[k], bank[k]
        require(
            a.dtype == b.dtype and len(b) == last - first and len(a) == 2 * TRAIN + VALIDATION,
            "Wrong bank dimensions",
        )
        bank[k] = torch.cat([a[:-VALIDATION], b, a[-VALIDATION:]])
    bank["row_ids"] = torch.cat([torch.arange(TRAIN), torch.arange(first - TRAIN, last + VALIDATION)])
