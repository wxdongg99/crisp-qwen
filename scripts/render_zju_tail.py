"""Reproduce a paired regional CFG experiment on the shared ZJU normal pool."""

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch

from zju_common import digest, read
from zju_edit import BatchEdit, guide, stack
from zju_maskbank import validate_rotation
from zju_pattern import pattern_batches
from zju_protocol import bank_plan
from zju_regional import decode, parity_check, sample
from zju_routes import resolve_routes, route_info
from zju_tail import PROMPT, TailLoader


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


def inputs(data, bank, full, views_sha):
    manifest = data / "manifest.json"
    rows = read(manifest)
    if validate_rotation(rows) != "mixed":
        raise ValueError("The normal pool must be shared")
    with np.load(bank) as archive:
        meta = json.loads(str(archive["meta"]))
        if meta["manifest"] != digest(manifest) or meta["views"] != views_sha:
            raise ValueError("LFP projection does not match the training views and mask manifest")
        keys = [r["key"] for r in rows]
        if archive["keys"].tolist() != keys or len(set(keys)) != len(rows):
            raise ValueError("Incorrect LFP map ordering")
        m = torch.from_numpy(archive["coverage"])
        if m.shape != (len(keys), 256) or not ((m >= 0) & (m <= 1)).all():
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


def pending(dest, info, resume):
    receipt, ledger = dest / "launch.json", dest / "records.jsonl"
    done = set()
    if not dest.exists():
        dest.mkdir(parents=True)
        receipt.write_text(json.dumps(info, indent=2))
    elif not resume or read(receipt) != info:
        raise ValueError("Resume only with identical weights, data, seeds and sampler settings")
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            slot = (row["key"], row["cfg"])
            if slot in done or slot[0] not in info["keys"] or slot[1] not in info["scales"]:
                raise ValueError(f"Unexpected output {slot}")
            if digest(dest / slot[1] / (slot[0] + ".png")) != row["sha256"]:
                raise ValueError(f"Image changed {slot}")
            done.add(slot)
    return done


def prepare(a, config, todo):
    pipe = BatchEdit.from_pretrained(config["model"], torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.requires_grad_(False).cuda().eval()
    cache = {}
    for _, chunk in todo:
        for row in chunk:
            image = guide(a.data, row)
            for caption in (PROMPT, ""):
                text, attn, pad = pipe.encode_prompt(prompt=caption, image=[image], device="cuda:0")
                if attn is not None or int(pad.sum()) != 64:
                    raise ValueError("Unexpected guide encoding")
                cache[row["key"], caption] = (text.cpu(), None, pad.cpu())
    pipe.text_encoder.cpu()
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    loader = TailLoader(pipe.transformer, config)
    pipe.transformer.requires_grad_(False).eval().cuda()
    pipe.vae.requires_grad_(False).eval().cuda()
    return pipe, cache, loader


@torch.no_grad()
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
    if config.get("tune") != "tail" or config["prompt"] != PROMPT or config["blocks"] != [30, 31]:
        raise ValueError("Expected a two-block short-prompt checkpoint")
    rows, maps = inputs(a.data, a.bank, a.full, config["views_sha"])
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
    done = pending(a.dest, info, a.resume)
    todo = [
        (target, b)
        for target, b in pattern_batches(rows, a.batch, bool(a.pattern_root))
        if any((r["key"], k) not in done for r in b for k in pairs)
    ]
    if not todo:
        print("Already verified", len(done))
        return
    pipe, cache, loader = prepare(a, config, todo)
    active = object()
    parity_file = a.dest / "parity.json"
    checked = read(parity_file).get("targets", {}) if parity_file.exists() else {}
    for target, chunk in todo:
        change = active != target
        if change:
            route = routes[target]
            loader.load(Path(route["checkpoint"]), {"adapter_sha": route["weight_sha"]})
            active = target
            print("Loaded", target, route["weight_sha"][:12], flush=True)
        pipe.guides = [guide(a.data, r) for r in chunk]
        pipe.layouts = {}
        prompts = [stack(pipe, [cache[r["key"], c] for r in chunk]) for c in (PROMPT, "")]
        seeds = [r["seed"] for r in chunk]
        coverage = torch.stack([maps[r["key"]] for r in chunk]).cuda()
        # FP32 tail and projection under the same BF16 autocast as training.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            if change:
                diff = parity_check(pipe, prompts, seeds, coverage)
                print("Uniform CFG parity", diff, flush=True)
                parity = dict(max_abs=diff, steps=2, scale=3)
                if target is not None:
                    checked[target] = diff
                    parity.update(targets=checked, max_abs=max(checked.values()))
                parity_file.write_text(json.dumps(parity))
            for key, pair in pairs.items():
                if all((r["key"], key) in done for r in chunk):
                    continue
                z = sample(pipe, prompts, seeds, coverage, a.steps, pair)
                with torch.autocast("cuda", enabled=False):
                    images = decode(pipe, z)
                for r, image in zip(chunk, images, strict=True):
                    slot = r["key"], key
                    if slot in done:
                        continue
                    path = a.dest / key / (r["key"] + ".png")
                    path.parent.mkdir(exist_ok=True)
                    if image.size != (256, 256):
                        raise ValueError("Incorrect output size")
                    tmp = path.with_suffix(".partial")
                    image.save(tmp, format="PNG")
                    tmp.replace(path)
                    record = {
                        field: r[field] for field in ("key", "seed", "guide_sha", "mask_sha", "base_sha")
                    }
                    record.update(cfg=key, sha256=digest(path))
                    if target is not None:
                        record.update(pattern=target, weight_sha=route["weight_sha"])
                    with (a.dest / "records.jsonl").open("a") as f:
                        print(json.dumps(record), file=f)
                    done.add(slot)
                print("rendered", len(done), "/", len(rows) * len(pairs), key, flush=True)
    print("completed", len(done), "peak MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="One shared or single-pattern checkpoint")
    source.add_argument("--pattern-root", type=Path, help="Root containing the four pattern runs")
    p.add_argument("--pattern-step", type=int, help="Same step for every class, default latest")
    for arg in ("data", "bank", "dest"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--cfg", type=scales, nargs="+", default=[(3, 3), (3, 1), (5, 1)])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=bank_plan()["render_steps"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
