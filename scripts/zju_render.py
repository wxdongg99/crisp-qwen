"""One cache, batch, sample and receipt loop for the three historical Qwen CLIs."""

import gc
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from zju_common import atomic_json, locked, read, require
from zju_edit import BatchEdit, guide, stack
from zju_protocol import GUIDE_SLOTS, SIZE
from zju_regional import decode, generators, parity_check, sample
from zju_run import ImageRun, image_path
from zju_tail import TailLoader
from zju_tokens import FabricTokens


@dataclass
class Batch:
    target: str
    rows: list
    settings: list  # (guidance, expected records) pairs, in stable generation order


def condition(data, row):
    if "split" not in row:
        return guide(data, row)
    image = "guide.png" if row["split"] == "val" else "base_guide.png"
    with Image.open(data / "pairs" / row["key"] / image) as f:
        return f.convert("RGBA")


def encode(pipe, data, batches, captions, tokens):
    pipe.text_encoder.requires_grad_(False).cuda().eval()
    hook = FabricTokens(pipe, tokens) if tokens else None
    cached = {}
    try:
        for batch in batches:
            for row in batch.rows:
                key = row["key"]
                if key in cached:
                    continue
                image = condition(data, row)
                states = []
                for i, text in enumerate(captions(row)):
                    if hook:
                        hook.label = row["label"] if i == 0 else None
                    e, attn, pad = pipe.encode_prompt(prompt=text, image=[image], device="cuda:0")
                    require(attn is None and int(pad.sum()) == GUIDE_SLOTS, "Unexpected image slots")
                    states.append((e.cpu(), None, pad.cpu()))
                cached[key] = states
    finally:
        if hook:
            hook.handle.remove()
        pipe.text_encoder.cpu()
        pipe.text_encoder = None
    return cached


def global_sample(pipe, prompts, seeds, steps, scale):
    calls = Counter()

    def count(module, args, kwargs):
        calls[id(kwargs["kv_cache"])] += 1

    with pipe.transformer.register_forward_pre_hook(count, with_kwargs=True):
        images = pipe(
            image=pipe.guides[0],
            prompt_embeds=prompts[0],
            negative_prompt_embeds=prompts[1] if scale > 1 else None,
            true_cfg_scale=scale,
            generator=generators(seeds),
            width=SIZE,
            height=SIZE,
            output_resolution=SIZE,
            num_inference_steps=steps,
            num_images_per_prompt=len(seeds) // len(pipe.guides),
            use_kv_cache=True,
        ).images
    require(
        list(calls.values()) == [steps] * (2 if scale > 1 else 1) and pipe.num_timesteps == steps,
        f"Unexpected forward counts {calls}",
    )
    return images


def regional_sample(pipe, prompts, seeds, steps, pair, coverage, dest, target, change):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if change:
            diff = parity_check(pipe, prompts, seeds, coverage)
            path = dest / "parity.json"
            parity = dict(max_abs=diff, steps=2, scale=3)
            if target is not None:
                checked = read(path).get("targets", {}) if path.exists() else {}
                checked[target] = diff
                parity.update(targets=checked, max_abs=max(checked.values()))
            atomic_json(path, parity)
        z = sample(pipe, prompts, seeds, coverage, steps, pair)
    return decode(pipe, z)


def render(args, identity, batches, model, captions, *, config=None, routes=None, maps=None):
    """Preserve complete batches and seed positions on resume, even for a single missing PNG."""
    expected = {}
    todo = []
    for batch in batches:
        todo.append(batch)
        for _, records in batch.settings:
            for record in records:
                rel = image_path(record)
                require(rel not in expected, f"Duplicate planned output {rel}")
                expected[rel] = record
    require(expected, "No images to generate")
    with locked(args.dest.parent / f".{args.dest.name}.render.lock"):
        run = ImageRun(args.dest, identity, args.resume, expected)
        for job in todo:
            job.settings = [
                (s, rs) for s, rs in job.settings if any(image_path(r) not in run.done for r in rs)
            ]
        pending = [job for job in todo if job.settings]
        if pending:
            _execute(args, model, pending, captions, config, routes, maps, run)
        run.finish()


@torch.no_grad()
def _execute(args, model, jobs, captions, config, routes, maps, run):
    pipe = BatchEdit.from_pretrained(model, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    cache = encode(pipe, args.data, jobs, captions, getattr(args, "tokens", None))
    gc.collect()
    torch.cuda.empty_cache()
    loader = TailLoader(pipe.transformer, config) if routes else None
    pipe.transformer.requires_grad_(False).eval().cuda()
    pipe.vae.requires_grad_(False).eval().cuda()
    active = object()
    for job in jobs:
        target, rows = job.target, job.rows
        change = active != target
        if change:
            if loader:
                route = routes[target]
                loader.load(Path(route["checkpoint"]), {"adapter_sha": route["weight_sha"]})
            elif target == "lora":
                pipe.load_lora_weights(str(args.adapter), local_files_only=True)
                pipe.transformer.eval()
                require(len(pipe.get_active_adapters()) == 1, "Missing adapter")
            active = target
        pipe.guides = [condition(args.data, r) for r in rows]
        pipe.layouts = {}
        prompts = [stack(pipe, states) for states in zip(*(cache[r["key"]] for r in rows))]
        coverage = torch.stack([maps[r["key"]] for r in rows]).cuda() if maps is not None else None
        for setting, records in job.settings:
            seeds = [r.get("actual_seed", r["seed"]) for r in records]
            if coverage is None:
                images = global_sample(pipe, prompts, seeds, args.steps, setting)
            else:
                images = regional_sample(
                    pipe, prompts, seeds, args.steps, setting, coverage, args.dest, target, change
                )
            change = False
            require(len(images) == len(records), "Unexpected sample count")
            for image, record in zip(images, records):
                run.save(image, record)
            print("rendered", len(run.done), "/", len(run.expected), setting, flush=True)


def pilot_batches(data, rows, seeds, modes, steps):
    for mode in modes:
        for i, row in enumerate(rows):
            sha = hashlib.sha256(condition(data, row).tobytes()).hexdigest()
            records = [
                dict(
                    mode=mode,
                    key=row["key"],
                    split=row["split"],
                    seed=seed,
                    actual_seed=seed * 1000 + i,
                    steps=steps,
                    slots=GUIDE_SLOTS,
                    prompt=row["caption"],
                    condition_sha=sha,
                )
                for seed in seeds
            ]
            yield Batch(mode, [row], [(1.0, records)])
