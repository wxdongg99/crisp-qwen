"""Plan a regional guidance sweep for shared or independently routed DiT tails."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from zju_common import digest, read
from zju_maskbank import validate_rotation
from zju_pattern import pattern_batches
from zju_protocol import TARGET_TOKENS, bank_plan
from zju_render import Batch, render
from zju_routes import resolve_routes, route_info
from zju_tail import PROMPT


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


def run(a):
    if a.pattern_root:
        config, routes = resolve_routes(a.pattern_root, a.pattern_step)
        identity = {"routes": routes, "step": next(iter(routes.values()))["step"]}
    else:
        if a.pattern_step is not None:
            raise ValueError("--pattern-step needs --pattern-root")
        pattern = read(a.checkpoint.parent / "config.json").get("pattern")
        config, identity = route_info(a.checkpoint, pattern)
        routes = {None: identity}
    if config.get("tune") != "tail" or config["prompt"] != PROMPT:
        raise ValueError("Expected a two-block short-prompt checkpoint")
    rows, maps = inputs(
        a.data,
        a.bank,
        a.full,
        config["views_sha"],
        bank_plan(a.protocol)["ids_per_pattern"] if a.protocol else None,
    )
    if not a.pattern_root and config.get("pattern"):
        rows = [row for row in rows if row["label"] == config["pattern"]]
    pairs = {label(pair): list(pair) for pair in a.cfg}
    if len(pairs) != len(a.cfg) or a.batch < 1 or a.steps < 1 or not 0 <= a.shard < a.shards:
        raise ValueError("Invalid CFG, batch, steps or sharding")
    rows = rows[a.shard :: a.shards]
    if not rows:
        raise ValueError("Empty shard")
    info = dict(
        **identity,
        bank_sha=digest(a.bank),
        input_sha=digest(a.data / ("manifest.json" if a.full else "preview.json")),
        steps=a.steps,
        batch=a.batch,
        prompt=PROMPT,
        negative="",
        scales=pairs,
        keys=[r["key"] for r in rows],
        shard=a.shard,
        shards=a.shards,
    )

    def jobs():
        for target, chunk in pattern_batches(rows, a.batch, bool(a.pattern_root)):
            settings = []
            for key, pair in pairs.items():
                records = []
                for row in chunk:
                    record = {k: row[k] for k in ("key", "seed", "guide_sha", "mask_sha", "base_sha")}
                    record["cfg"] = key
                    if target is not None:
                        record.update(pattern=target, weight_sha=routes[target]["weight_sha"])
                    records.append(record)
                settings.append((pair, records))
            yield Batch(target, chunk, settings)

    render(
        a,
        info,
        jobs(),
        config["model"],
        lambda row: (PROMPT, ""),
        config=config,
        routes=routes,
        maps=maps,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="One shared or single-pattern checkpoint")
    source.add_argument("--pattern-root", type=Path, help="Root containing the four pattern runs")
    p.add_argument("--pattern-step", type=int, help="Same step for every class, default latest")
    for arg in ("data", "bank", "dest"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--protocol", type=Path, help="Mask bank protocol for non-default counts")
    p.add_argument("--cfg", type=scales, nargs="+", default=[(3, 3), (3, 1), (5, 1)])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=bank_plan()["render_steps"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
