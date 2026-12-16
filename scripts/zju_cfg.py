"""Render one image bank with shared, token or per-pattern weights and global or regional CFG."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from zju_adapters import INFERENCE
from zju_common import digest, guidance_kwargs, read, require
from zju_maskbank import validate_rotation
from zju_pattern import pattern_batches
from zju_protocol import TARGET_TOKENS, bank_plan
from zju_render import Batch, RenderSpec, render
from zju_routes import resolve_routes, route_info
from zju_vae import add_vae, default_model, resolve_vae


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
    if a.tokens:
        return (
            {"tune": "tokens"},
            None,
            dict(tokens=str(a.tokens), adapter=None, weight_sha=digest(a.tokens)),
        )
    folder = a.checkpoint
    file = folder.parent / "config.json"
    config = read(file) if file.is_file() else {}
    adapter = INFERENCE[config.get("tune", "lora")]
    if adapter.spatial:
        config, route = route_info(folder, config.get("pattern"))
        return config, {None: route}, route
    weight_sha = digest(folder / adapter.filename)
    if (folder / "validation.json").is_file():
        require(
            read(folder / "validation.json")["adapter_sha"] == weight_sha, "Changed checkpoint weights"
        )
    return config, None, dict(adapter=str(folder), weight_sha=weight_sha)


def bank_batches(rows, batch, routes, steps, settings, regional):
    routed = bool(routes and None not in routes)
    for target, chunk in pattern_batches(rows, batch, routed):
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
    regional = INFERENCE[kind].spatial or a.cfg is not None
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
    if not INFERENCE[kind].spatial:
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
    render(spec, info, bank_batches(rows, a.batch, routes, a.steps, settings, regional))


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
