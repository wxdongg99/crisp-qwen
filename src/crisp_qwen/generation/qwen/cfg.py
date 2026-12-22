"""Render one image bank with shared, token or per-pattern weights and global or regional CFG."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from crisp_qwen.generation.adapters.registry import INFERENCE
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.guidance import guidance_kwargs
from crisp_qwen.core.io import read, require
from crisp_qwen.data.zju.rotation import validate_rotation
from crisp_qwen.generation.qwen.batches import pattern_batches
from crisp_qwen.core.geometry import TARGET_TOKENS
from crisp_qwen.data.zju.protocol import bank_plan
from crisp_qwen.generation.qwen.render import Batch, RenderSpec, render
from crisp_qwen.generation.qwen.routes import resolve_routes
from crisp_qwen.generation.qwen.vae import add_vae, default_model, resolve_vae


def scales(value):
    try:
        inside, outside = map(float, value.split("/"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("Specify inside/outside, e.g. 5/1") from e
    if not all(math.isfinite(s) and s >= 0 for s in (inside, outside)):
        raise argparse.ArgumentTypeError("Use finite nonnegative scales")
    return inside, outside


def label(pair):
    return "cfg-" + "-".join(f"{s:g}" for s in pair)


def inputs(data, bank, full, views_sha, per=None):
    manifest = data / "manifest.json"
    rows = read(manifest)
    if validate_rotation(rows, per) != "mixed":
        raise ValueError("The normal pool must be shared")
    with np.load(bank) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta["manifest"] != digest(manifest) or meta["views"] != views_sha:
            raise ValueError("LFP projection does not match the training views and mask manifest")
        keys = [r["key"] for r in rows]
        if archive["keys"].tolist() != keys or len(set(keys)) != len(rows):
            raise ValueError("Incorrect LFP map ordering")
        m = torch.from_numpy(archive["coverage"])
        if m.shape != (len(keys), TARGET_TOKENS) or not ((m >= 0) & (m <= 1)).all():
            raise ValueError("Invalid mask coverage")
    index = dict(zip(keys, rows))
    selected = rows if full else read(data / "preview.json")
    if (
        not selected
        or len({r["key"] for r in selected}) != len(selected)
        or any(r != index.get(r["key"]) for r in selected)
    ):
        raise ValueError("Invalid selection")
    return selected, dict(zip(keys, m))


def resolve_source(a):
    if a.pattern_root:
        config, routes = resolve_routes(a.pattern_root, a.pattern_step)
        return config, routes, dict(routes=routes, step=next(iter(routes.values()))["step"])
    require(a.pattern_step is None, "--pattern-step needs --pattern-root")
    folder = a.tokens or a.checkpoint
    file = folder.parent / "config.json"
    config = {"tune": "tokens"} if a.tokens else {}
    if not a.tokens and file.is_file():
        config = read(file)
    return INFERENCE[config.get("tune", "lora")].checkpoint(folder, config)


def bank_batches(rows, batch, routes, steps, settings, regional, *, unit=None):
    routed = bool(routes and None not in routes)
    for target, chunk in pattern_batches(rows, batch, routed, unit=unit):
        plans = []
        for setting, value in settings.items():
            records = []
            for row in chunk:
                record = {k: row[k] for k in ("key", "seed", "guide_sha", "mask_sha")}
                record["setting"] = setting
                if regional:
                    record.update(cfg=setting, base_sha=row["base_sha"])
                else:
                    record.update(scale=value, calls=[steps] * (2 if value > 1 else 1))
                if routed:
                    record.update(pattern=target, weight_sha=routes[target]["weight_sha"])
                records.append(record)
            plans.append((value, records))
        yield Batch(target, chunk, plans)


def run(a):
    config, routes, source = resolve_source(a)
    kind = config.get("tune", "lora")
    model = config.get("model", a.model)
    unit_path = a.data / "unit.json"
    unit = config.get("unit")
    if unit is not None or unit_path.exists():
        require(
            unit is not None and unit_path.is_file() and read(unit_path) == unit,
            "Wrong dataset, category or defect weights",
        )
        source.update(unit_sha=digest(unit_path))
    prior = read(a.dest / "launch.json") if a.resume and (a.dest / "launch.json").is_file() else None
    regional = INFERENCE[kind].needs_coverage(config) or a.cfg is not None
    if prior and a.bank and not a.scales:
        # A historical tail without a projection could still use a regional sampler.
        regional = regional or "bank_sha" in prior
    plan = bank_plan(a.protocol) if a.protocol else None
    manifest = a.data / ("manifest.json" if a.full else "preview.json")
    if regional:
        require(
            a.bank and not a.scales and "views_sha" in config,
            "Regional sampling needs --bank, training views and --cfg pairs",
        )
        rows, maps = inputs(
            a.data, a.bank, a.full, config["views_sha"], plan["ids_per_pattern"] if plan else None
        )
        pairs = a.cfg or [(3, 3), (3, 1), (5, 1)]
        settings = {label(pair): list(pair) for pair in pairs}
        require(len(settings) == len(pairs), "Duplicate regional scales")
        source.update(bank_sha=digest(a.bank))
        negative = a.negative
    else:
        require(not a.bank, "Use --cfg with --bank")
        rows, maps = read(manifest), None
        policies = {r.get("base_mode", "matched") for r in rows}
        require(len(policies) == 1 and policies <= {"mixed", "matched"}, "Mixed or unknown base policies")
        values = plan["scales"] if plan else (a.scales or [1.0, 1.5, 2.0, 3.0])
        if plan:
            a.steps, a.batch = plan["render_steps"], plan["render_batch"]
        for scale in values:
            guidance_kwargs(scale, a.negative)
        settings = {f"cfg-{s:g}": s for s in values}
        require(len(settings) == len(values), "Duplicate scales")
        negative = a.negative if max(values) > 1 else None
    if not a.pattern_root and config.get("pattern"):
        rows = [row for row in rows if row["label"] == config["pattern"]]
    require(
        a.batch > 0 and a.steps > 0 and 0 <= a.shard < a.shards and (a.limit is None or a.limit > 0),
        "Invalid batch, steps, limit or shard",
    )
    rows = rows[a.shard :: a.shards][: a.limit]
    require(rows and len({r["key"] for r in rows}) == len(rows), "Empty shard or repeated keys")
    if config.get("prompt"):
        source.update(prompt=config["prompt"])
    if prior is None or "model" in prior:
        source.update(model=str(model))
    info = dict(
        **source,
        input_sha=digest(manifest),
        steps=a.steps,
        batch=a.batch,
        negative=a.negative,
        scales=settings if regional else list(settings.values()),
        keys=[r["key"] for r in rows],
        shard=a.shard,
        shards=a.shards,
    )
    spec = RenderSpec(
        a.data,
        a.dest,
        model,
        resolve_vae(model, a.vae),
        kind,
        "regional" if regional else "global",
        a.steps,
        resume=a.resume,
        weights=a.tokens or a.checkpoint,
        config=config,
        routes=routes,
        maps=maps,
        negative=negative,
    )
    render(spec, info, bank_batches(rows, a.batch, routes, a.steps, settings, regional, unit=unit))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", "--adapter", type=Path)
    source.add_argument("--tokens", type=Path)
    source.add_argument("--pattern-root", type=Path)
    p.add_argument("--pattern-step", type=int)
    p.add_argument("--bank", type=Path)
    for arg in ("data", "dest"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--protocol", type=Path)
    guidance = p.add_mutually_exclusive_group()
    guidance.add_argument("--cfg", type=scales, nargs="+")
    guidance.add_argument("--scales", type=float, nargs="+")
    p.add_argument("--negative", default="")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=bank_plan()["render_steps"])
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
