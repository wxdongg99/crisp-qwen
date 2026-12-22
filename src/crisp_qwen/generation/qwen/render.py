"""One cache, batch, sample and receipt loop for the three historical Qwen CLIs."""

import gc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from crisp_qwen.generation.adapters.registry import INFERENCE
from crisp_qwen.core.io import locked, read, require
from crisp_qwen.generation.qwen.edit import BatchEdit, guide, stack
from crisp_qwen.core.geometry import GUIDE_SLOTS, SIZE
from crisp_qwen.generation.qwen.regional import decode, generators, parity_check, sample
from crisp_qwen.core.records import ImageRun, image_path
from crisp_qwen.generation.qwen.vae import VAE, pipeline


@dataclass
class Batch:
    target: str
    rows: list
    settings: list  # (guidance, expected records) pairs, in stable generation order


@dataclass(frozen=True)
class RenderSpec:
    data: Path
    dest: Path
    model: str
    vae: VAE
    kind: str
    guidance: str
    steps: int
    resume: bool = False
    weights: Path = None
    config: dict = None
    routes: dict = None
    maps: dict = None
    negative: str = None
    guide: object = guide

    @property
    def adapter(self):
        return INFERENCE[self.kind]

    def captions(self, row):
        yield self.adapter.prompt(row, self.config or {})
        if self.negative is not None:
            yield self.negative


def encode(pipe, spec, batches):
    pipe.text_encoder.requires_grad_(False).cuda().eval()
    hook = spec.adapter.text_hook(pipe, spec)
    cached = {}
    try:
        for batch in batches:
            for row in batch.rows:
                key = row["key"]
                if key in cached:
                    continue
                image = spec.guide(spec.data, row)
                states = []
                for i, text in enumerate(spec.captions(row)):
                    if hook:
                        hook.label = row["label"] if i == 0 else None
                    e, attn, pad = pipe.encode_prompt(prompt=text, image=[image], device="cuda:0")
                    require(attn is None and int(pad.sum()) == GUIDE_SLOTS, "Unexpected image slots")
                    states.append((e.cpu(), None, pad.cpu()))
                cached[key] = states
                if len(cached) % 100 == 0:
                    print("encoded", len(cached), flush=True)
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


def regional_sample(pipe, prompts, seeds, steps, pair, coverage, run, target, change):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if change:
            run.parity(target, parity_check(pipe, prompts, seeds, coverage))
        z = sample(pipe, prompts, seeds, coverage, steps, pair)
    return decode(pipe, z)


def render(spec, identity, batches):
    """Preflight the whole receipt, preserving paired seed positions even when resuming one image."""
    require(
        spec.guidance in ("global", "regional")
        and (spec.maps is not None) == (spec.guidance == "regional"),
        "Coverage and guidance must agree",
    )
    legacy = (
        spec.resume
        and (spec.dest / "launch.json").is_file()
        and "adapter_kind" not in read(spec.dest / "launch.json")
    )
    if legacy:
        require(spec.vae.identity["kind"] == "original", "Resume historical outputs with --vae original")
    else:
        identity = dict(identity, adapter_kind=spec.kind, guidance=spec.guidance, vae=spec.vae.identity)
    expected = {}
    todo = []
    for batch in batches:
        todo.append(batch)
        for _, records in batch.settings:
            for record in records:
                if legacy:
                    record.pop("setting", None)
                else:
                    require(record.get("setting"), "Each batch must declare its output setting")
                rel = image_path(record)
                require(rel not in expected, f"Duplicate planned output {rel}")
                expected[rel] = record
    require(expected, "No images to generate")
    with locked(spec.dest.parent / f".{spec.dest.name}.render.lock"):
        run = ImageRun(spec.dest, identity, spec.resume, expected)
        for job in todo:
            job.settings = [
                (s, rs) for s, rs in job.settings if any(image_path(r) not in run.done for r in rs)
            ]
        pending = [job for job in todo if job.settings]
        if pending:
            _execute(spec, pending, run)
        run.finish()


@torch.no_grad()
def _execute(spec, jobs, run):
    pipe = pipeline(BatchEdit, spec.model, spec.vae, torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    cache = encode(pipe, spec, jobs)
    gc.collect()
    torch.cuda.empty_cache()
    switch = spec.adapter.load_for_inference(pipe, spec)
    pipe.transformer.requires_grad_(False).eval().cuda()
    pipe.vae.requires_grad_(False).eval().cuda()
    active = object()
    for job in jobs:
        target, rows = job.target, job.rows
        change = active != target
        if change:
            switch(target)
            active = target
        pipe.guides = [spec.guide(spec.data, r) for r in rows]
        pipe.layouts = {}
        prompts = [stack(pipe, states) for states in zip(*(cache[r["key"]] for r in rows))]
        coverage = (
            torch.stack([spec.maps[r["key"]] for r in rows]).cuda() if spec.maps is not None else None
        )
        for setting, records in job.settings:
            seeds = [r.get("actual_seed", r["seed"]) for r in records]
            if coverage is None:
                with spec.adapter.global_context():
                    images = global_sample(pipe, prompts, seeds, spec.steps, setting)
            else:
                images = regional_sample(
                    pipe, prompts, seeds, spec.steps, setting, coverage, run, target, change
                )
            change = False
            require(len(images) == len(records), "Unexpected sample count")
            for image, record in zip(images, records):
                run.save(image, record)
            print("rendered", len(run.done), "/", len(run.expected), setting, flush=True)
