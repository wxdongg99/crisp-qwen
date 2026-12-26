"""Persist only the identity. CLI execution options are never written to a plan."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from copy import deepcopy
from crisp_qwen.core.io import CONFIGS, require, read
from crisp_qwen.core.job import path_option
from crisp_qwen.core.naming import valid_name
from crisp_qwen.data.spec import profile
from crisp_qwen.workflow.registry import resolve
from crisp_qwen.workflow.settings import identity
from crisp_qwen.workflow.provenance import revisions
from crisp_qwen.workflow.migrations import migrate, authenticate


@dataclass(frozen=True)
class Plan:
    _identity: dict

    def __post_init__(self):
        object.__setattr__(self, "_identity", MappingProxyType(deepcopy(self._identity)))

    @property
    def seeded(self):
        return "seeds" in self._identity

    def __getattr__(self, key):
        if key not in self._identity:
            raise AttributeError(key)
        return deepcopy(self._identity[key])

    def to_dict(self):
        return deepcopy(dict(self._identity))


def options(args, saved, *, retry=False, verified_tree=None):
    """Resolve defaults once. A restarted run must preserve its dataset and generation plan."""
    saved = migrate(saved)
    defaults = dict(read(CONFIGS / "generation.json"), dataset="zju", shards=len(args.gpus))
    config = dict(defaults if saved is None else saved)
    if retry:
        if (
            (args.dataset and args.dataset != config["dataset"])
            or (args.root and args.root != config.get("root"))
            or (args.category and args.category != config.get("category"))
        ):
            config.pop("labels", None)
            if args.dataset and args.dataset != config["dataset"]:
                config = dict(defaults)
        if args.conditions_from and not config.get("conditions_from") and not args.masks:
            config.pop("masks", None)
        if config.pop("skipped", None) and not args.labels:
            config.pop("labels", None)
    metadata = revisions(verified_tree) if verified_tree else revisions()
    config.update(identity(args))
    dataset = config["dataset"]
    if verified_tree and saved["dataset"] == dataset:
        dataset = (
            verified_tree / "profile.json"
            if dataset.endswith(".json")
            else verified_tree / "configs/datasets" / (dataset + ".json")
        )
    spec = profile(dataset)
    require(valid_name(config["method"]) and config["method"] != "bank", "Use a non-reserved method name")
    require(
        all(config[k] > 0 for k in ("steps", "samples", "render_steps", "batch"))
        and math.isfinite(config["scale"])
        and config["scale"] >= 1,
        "Invalid budget or CFG scale",
    )
    if "probability" in config:
        require(
            config["augmentation"] != "legacy" and 0 <= config["probability"] <= 1,
            "Invalid augmentation probability",
        )
    if config.get("conditions_from"):
        config["conditions_from"] = str(Path(config["conditions_from"]).resolve())
    mask_env = spec["masks_env"]
    if config.get("conditions_from") and os.environ.get(mask_env + "_ARCHIVE"):
        mask_env += "_ARCHIVE"
    config.update(
        spec=spec,
        root=path_option(config.get("root"), spec["root_env"], args.dry_run),
        masks=path_option(config.get("masks"), mask_env, args.dry_run),
    )
    parts = resolve(spec)
    current = saved is None or retry or "code" in config
    parts.dataset.configure(config, args, initial=saved is None or retry, current=current)
    parts.evaluator.configure(config, args, current=current)
    if config["projection"] == "lfp":
        for k in ("config", "checkpoint"):
            config[k] = path_option(config.get(k), "LFP_" + k.upper(), args.dry_run)
    else:
        require(
            not config.get("config") and not config.get("checkpoint"), "LFP paths need --projection lfp"
        )
    authenticate(config, saved, metadata, args, retry, verify_only=verified_tree is not None)
    return Plan(config)
