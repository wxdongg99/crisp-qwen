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


def options(args, saved, *, retry=False):
    """Resolve defaults once. A restarted run must preserve its dataset and generation plan."""
    saved = migrate(saved)
    base = read(CONFIGS / "zju_cfg345.json")
    defaults = dict(
        dataset="zju",
        method="qwen_lora",
        steps=base["generator_step"],
        samples=base["ids_per_pattern"],
        render_steps=base["render_steps"],
        batch=base["render_batch"],
        scale=base["scales"][0],
        augmentation="crisp-v2",
        projection="area",
        mask_policy="strict",
        shards=len(args.gpus),
    )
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
    metadata = revisions()
    for k, v in vars(args).items():
        if (
            k
            not in (
                "run",
                "resume",
                "stages",
                "dry_run",
                "gpus",
                "categories",
                "worker",
                "wait_for_gpu",
                "keep_going",
                "retry_oom",
                "allow_partial",
                "refresh_code",
                "collect",
                "export_workers",
                "plan",
            )
            and v is not None
        ):
            config[k] = v
    spec = profile(config["dataset"])
    require(valid_name(config["method"]) and config["method"] != "bank", "Use a non-reserved method name")
    require(
        all(config[k] > 0 for k in ("steps", "samples", "render_steps", "batch"))
        and math.isfinite(config["scale"])
        and config["scale"] > 1,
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
    authenticate(config, saved, metadata, args, retry)
    return Plan(config)
