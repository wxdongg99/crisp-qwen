"""Choose a T2I budget from training sources alone. Never count repeats or held-out masks."""

import hashlib
import json
from collections import defaultdict

from crisp_qwen.core.io import ROOT, read, require
from crisp_qwen.data.spec import component

PRESET = ROOT / "configs/mvtec_mask_schedule.json"
DESCRIPTIONS = {name: ROOT / "configs" / f"{name}_mask_prompts.json" for name in ("mvtec", "visa")}
DEFAULT = "ema50n"
MULTIPLIERS = {DEFAULT: 50, "ema100n": 100}
RAW = "raw500"
RAW_STEPS = 500
GRID = 100
DECAY = 0.99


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


def strategy_for(args):
    choice = getattr(args, "strategy", None)
    if args.independent or args.steps is not None or getattr(args, "legacy", False):
        require(
            choice is None, "Do not combine a shared strategy with --steps, --independent or a legacy run"
        )
        return None
    require(choice is None or choice in (*MULTIPLIERS, RAW), "Unknown T2I strategy")
    return choice or DEFAULT


def product_counts(meta):
    sources = defaultdict(set)
    for key, group in meta["groups"].items():
        product, _ = map(component, key.split("/"))
        require(group["support"], f"No training masks for {key}")
        for i in group["support"]:
            row = meta["rows"][i]
            require(row["group"] == key and row["role"] == "support", "Wrong training split")
            sources[product].add(row["pixels"])
    require(sources, "Empty training panel")
    return {p: len(v) for p, v in sources.items()}


def shared_steps(strategy, count):
    require(type(count) is int and count > 0, "No distinct support masks")
    if strategy == RAW:
        return RAW_STEPS
    # The loss screen used 100-step snapshots, nearest with halfway cases rounded up.
    return max(GRID, ((MULTIPLIERS[strategy] * count + GRID // 2) // GRID) * GRID)


def budgets(meta, args, profile):
    strategy = strategy_for(args)
    checkpoint = args.checkpoint_steps
    if strategy:
        counts = product_counts(meta)
        lengths = {p if len(counts) > 1 else None: shared_steps(strategy, n) for p, n in counts.items()}
        return (
            lengths,
            checkpoint if checkpoint is not None else (500 if strategy in MULTIPLIERS else 250),
            False,
        )
    # Explicit per-defect/manual experiments and old training.json files keep their old contract.
    matched = matching_profile(meta, args.arm, args.vae, profile)
    independent = (
        matched if getattr(args, "legacy", False) and args.independent is None else bool(args.independent)
    )
    preset = matched and independent
    if checkpoint is None:
        checkpoint = profile["checkpoint_steps"] if preset else 250
    lengths = {}
    for key in meta["groups"] if independent else [None]:
        length = args.steps
        if length is None:
            length = profile["steps"][key] if preset else RAW_STEPS
        require(type(length) is int and length > 0, "Expected a positive LoRA budget")
        lengths[key] = length
    return lengths, checkpoint, preset and args.steps is None


def data_defaults(spec, groups):
    """Keep known product prompts even when a panel also contains new labels."""
    source = DESCRIPTIONS.get(spec["name"])
    texts = read(source) if source else {}
    count = read(PRESET)["per_class"]
    compatible = set(groups) <= texts.keys() and all(
        count % len(g["support"]) == 0 for g in groups.values()
    )
    return texts, count if compatible else None
