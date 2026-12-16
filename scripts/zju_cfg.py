"""Global guidance on an image bank, optionally using LoRA or fabric tokens."""

import argparse
from pathlib import Path

from zju_common import digest, guidance_kwargs, read
from zju_edit import batches
from zju_protocol import bank_plan
from zju_render import Batch, render


def run(a):
    if getattr(a, "protocol", None):
        plan = bank_plan(a.protocol)
        a.scales = plan["scales"]
        a.steps = plan["render_steps"]
        a.batch = plan["render_batch"]
    if not a.scales or len(set(a.scales)) != len(a.scales) or a.batch < 1 or a.steps < 1:
        raise ValueError("Expected unique CFG values and a positive batch size and steps")
    for s in a.scales:
        guidance_kwargs(s, a.negative)
    spec = a.data / ("manifest.json" if a.full else "preview.json")
    all_rows = read(spec)
    policies = {r.get("base_mode", "matched") for r in all_rows}
    if len(policies) != 1 or not policies.issubset({"mixed", "matched"}):
        raise ValueError("Mixed or unknown base policies in input manifest")
    print("Normal pool in prepared inputs:", policies.pop(), flush=True)
    if not (0 <= a.shard < a.shards):
        raise ValueError("Invalid shard")
    rows = all_rows[a.shard :: a.shards]
    if a.limit:
        rows = rows[: a.limit]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Unexpected sample IDs")
    weight = a.tokens or a.adapter / "pytorch_lora_weights.safetensors"
    info = dict(
        model=a.model,
        adapter=str(a.adapter),
        weight_sha=digest(weight),
        input_sha=digest(spec),
        scales=a.scales,
        negative=a.negative,
        steps=a.steps,
        batch=a.batch,
        shard=a.shard,
        shards=a.shards,
        keys=[r["key"] for r in rows],
    )
    train_config = weight.parent.parent / "config.json"
    caption = read(train_config).get("prompt") if not a.tokens and train_config.is_file() else None
    if caption:
        info["prompt"] = caption
    if a.tokens:
        info.update(tokens=str(a.tokens), adapter=None)

    def captions(row):
        return [caption or row["caption"]] + ([a.negative] if max(a.scales) > 1 else [])

    def jobs():
        for chunk in batches(rows, a.batch):
            settings = []
            for scale in a.scales:
                records = [
                    dict(
                        key=r["key"],
                        scale=scale,
                        seed=r["seed"],
                        guide_sha=r["guide_sha"],
                        mask_sha=r["mask_sha"],
                        calls=[a.steps] * (2 if scale > 1 else 1),
                    )
                    for r in chunk
                ]
                settings.append((scale, records))
            yield Batch("tokens" if a.tokens else "lora", chunk, settings)

    render(a, info, jobs(), a.model, captions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path)
    source.add_argument("--tokens", type=Path)
    for opt in ("data", "dest"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--protocol", type=Path, help="Use the frozen full-bank render settings")
    p.add_argument("--steps", type=int, default=bank_plan()["render_steps"])
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    p.add_argument("--negative", default="")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
