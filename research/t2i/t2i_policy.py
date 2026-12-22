"""Resolve T2I training budgets without transferring a tuned preset to unrelated annotations."""

import hashlib
import json

from crisp_qwen.core.io import ROOT, read, require

PRESET = ROOT / "configs/mvtec_mask_schedule.json"
DESCRIPTIONS = ROOT / "configs/mvtec_mask_prompts.json"


def signature(meta, label):
    """Only training content matters. Panel ordering, paths and held-out masks may differ."""
    g = meta["groups"][label]
    payload = [g["prompt"], [meta["rows"][i]["pixels"] for i in g["support"]]]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def matching_profile(meta, arm, vae, profile):
    if (
        not profile
        or meta["dataset"]["name"] != profile["dataset"]
        or arm != profile["arm"]
        or vae != profile["vae"]
        or meta["per_class"] != profile["per_class"]
    ):
        return False
    return all(
        label in profile["steps"] and signature(meta, label) == profile["signatures"].get(label)
        for label in meta["groups"]
    )


def budgets(meta, args, profile):
    matched = matching_profile(meta, args.arm, args.vae, profile)
    independent = matched if args.independent is None else args.independent
    preset = matched and independent
    checkpoint = args.checkpoint_steps
    if checkpoint is None:
        checkpoint = profile["checkpoint_steps"] if preset else 250
    lengths = {}
    for key in meta["groups"] if independent else [None]:
        length = args.steps
        if length is None:
            length = profile["steps"][key] if preset else 500
        require(type(length) is int and length > 0, "Expected a positive LoRA budget")
        lengths[key] = length
    return lengths, checkpoint, preset and args.steps is None


def data_defaults(spec, groups):
    if spec["name"] == "mvtec" and set(groups) <= read(DESCRIPTIONS).keys():
        count = read(PRESET)["per_class"]
        if all(count % len(g["support"]) == 0 for g in groups.values()):
            return DESCRIPTIONS, count
    return None, None
