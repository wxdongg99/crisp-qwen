"""Paired 2x2 high/low T2I intervention. Branch the same Euler path at real t=500."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.io import read, require, atomic_json, staged_dir
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae, default_model
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_mask_render import binarize
from research.t2i.train_t2i_mask import WEIGHTS

ARMS = {"A": (300, 300), "B": (800, 800), "C": (300, 800), "D": (800, 300)}
SEEDS = {"main": (17001, 64), "check": (37001, 32)}
BATCH = 16
STEPS = 40


def split_at(times):
    values = np.asarray(times)
    require(
        values.shape == (STEPS,) and np.all(np.diff(values) < 0) and values[0] >= 500 > values[-1] > 0,
        "Wrong time schedule",
    )
    return int(np.sum(values >= 500))


def schedule(pipe):
    from crisp_qwen.generation.qwen.compat import calculate_shift, retrieve_timesteps

    s = deepcopy(pipe.scheduler)
    cfg = s.config
    require(
        not cfg.stochastic_sampling
        and pipe.config.sample_sigmas is None
        and pipe.transformer.config.causal_condition,
        "Expected deterministic causal Qwen",
    )
    mu = calculate_shift(
        256, cfg.base_image_seq_len, cfg.max_image_seq_len, cfg.base_shift, cfg.max_shift
    )
    ts, n = retrieve_timesteps(s, STEPS, "cuda", sigmas=np.linspace(1, 1 / STEPS, STEPS), mu=mu)
    cut = split_at(ts.tolist())
    require(n == STEPS and cut == 25 and s.order == 1, "Changed schedule")
    return s, cut


def segment(net, prompt, x, schedule, start, end, cache):
    """The scheduler has no multistep history. KV stores only text and belongs to the active adapter."""
    import torch

    sched = deepcopy(schedule)
    sched.set_begin_index(start)
    slots = torch.zeros(len(x), prompt.shape[1] + 64, dtype=torch.bool, device=x.device)
    slots[:, -64:] = True
    shapes = [[(1, 16, 16)]] * len(x)
    for i in range(start, end):
        t = sched.timesteps[i]
        with net.cache_context("cond", timestep=t):
            v = net(
                hidden_states=x,
                timestep=t.expand(len(x)).to(x.dtype) / 1000,
                encoder_hidden_states=prompt,
                encoder_hidden_states_mask=None,
                img_shapes=shapes,
                img_mask=slots,
                attention_kwargs={},
                kv_cache=cache,
                kv_cache_mode="extract" if i == 0 else "cached",
                return_dict=False,
            )[0][:, -x.shape[1] :]
        if i == end - 1 and start == 0:
            clean = (x.float() - t.float() / 1000 * v.float()).to(x.dtype)
        x = sched.step(v, t, x, return_dict=False)[0]
    return x, clean if start == 0 else None


def decode_masks(pipe, x):
    from crisp_qwen.generation.qwen.compat import unpack_latents

    z = unpack_latents(pipe, x).to(pipe.vae.dtype)

    def field(v):
        return z.new_tensor(v).view(1, -1, 1, 1, 1)

    cfg = pipe.vae.config
    decoded = pipe.vae.decode(z * field(cfg.latents_std) + field(cfg.latents_mean), return_dict=False)[0][
        :, :, 0
    ]
    return np.stack([binarize(im) for im in pipe.image_processor.postprocess(decoded, output_type="pil")])


def paired(pipe, sched, cut, text, tensors, seeds, verify):
    import torch
    from crisp_qwen.generation.qwen.compat import QwenImage21KVCache

    net = pipe.transformer
    prompt = text.repeat(len(seeds), 1, 1)

    def generators():
        return [torch.Generator(device="cuda").manual_seed(s) for s in seeds]

    x, _ = pipe.prepare_latents(
        None, len(seeds), net.config.in_channels, 256, 256, prompt.dtype, "cuda", generators()
    )
    require(x.shape == (len(seeds), 256, 64) and x.dtype == torch.bfloat16, "Unexpected noise")

    def signature(z):
        return [hash_bytes(r) for r in z.contiguous().view(torch.uint8).cpu().numpy()]

    kv = {}
    states = {}
    preview = {}
    trace = dict(initial=signature(x))
    for w in (300, 800):
        copy_adapter(net, tensors[w])
        kv[w] = QwenImage21KVCache(len(net.transformer_blocks))
        states[w], estimate = segment(net, prompt, x.clone(), sched, 0, cut, kv[w])
        trace[str(w)] = signature(states[w])
        preview[w] = decode_masks(pipe, estimate)
    values = {}
    for arm in "BCAD":
        high, low = ARMS[arm]
        copy_adapter(net, tensors[low])
        y, _ = segment(net, prompt, states[high].clone(), sched, cut, STEPS, kv[low])
        if verify:
            # Independent full pipeline with the low adapter's own KV, replacing its prefix at the cut.
            def branch(p, i, t, kw):
                if i + 1 == cut:
                    if high == low:
                        require(torch.equal(kw["latents"], states[high]), "High-prefix replay mismatch")
                    return {"latents": states[high].clone()}
                return {}

            ref = pipe(
                prompt_embeds=prompt,
                output_resolution=256,
                height=256,
                width=256,
                num_inference_steps=STEPS,
                true_cfg_scale=1.0,
                generator=generators(),
                callback_on_step_end=branch,
                output_type="latent",
            ).images
            require(torch.equal(y, ref), f"Pipeline mismatch {arm}, max={float((y - ref).abs().max())}")
            print("exact", arm, flush=True)
        values[arm] = decode_masks(pipe, y)
        trace[arm] = signature(y)
    out = np.stack([*(values[k] for k in ARMS), preview[300], preview[800]])
    return np.packbits(out, axis=-1), trace


def run(a):
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline

    tasks = read(a.inputs / "plan.json")
    roots = dict(sweep=a.sweep, transfer=a.transfer)
    queue = [(task, mode) for mode in SEEDS for task in tasks if task[mode] == a.slot]
    require(len(tasks) == 28 and queue, "Bad worker assignment")

    def weight(task, w):
        f = roots[task["kind"]] / str(w) / task["group"] / WEIGHTS
        require(digest(f) == task["weights"][str(w)], f"Wrong LoRA {f}")
        return f

    vae = resolve_vae(a.model)
    pipe = pipeline(QwenImage21Pipeline, a.model, vae, torch.bfloat16, text_encoder=None)
    pipe.set_progress_bar_config(disable=True)
    pipe.transformer.requires_grad_(False).cuda().eval()
    pipe.vae.requires_grad_(False).cuda().eval()
    pipe.vae.enable_slicing()
    activate(pipe, weight(queue[0][0], 300))
    sched, cut = schedule(pipe)
    print("route", a.slot, cut, sched.timesteps[cut - 1 : cut + 1], flush=True)
    with torch.inference_mode():
        for task, mode in queue:
            prompt = a.inputs / task["file"]
            require(digest(prompt) == task["sha"], "Changed prompt")
            embed = load_file(str(prompt), device="cuda")["prompt"]
            tensors = {w: load_file(str(weight(task, w)), device="cuda") for w in (300, 800)}
            seed, n = SEEDS[mode]
            for start in range(0, n, BATCH):
                dest = a.out / f"{mode}-{task['index']:02d}-{start:02d}"
                seeds = list(range(seed + start, seed + start + BATCH))
                if dest.is_dir():
                    info = read(dest / "run.json")
                    require(
                        info["task"] == task
                        and info["seeds"] == seeds
                        and info["sha"] == digest(dest / "masks.npz"),
                        "Partial or stale output",
                    )
                    continue
                check = a.verify and start == 0 and task == queue[0][0] and mode == "main"
                masks, trace = paired(pipe, sched, cut, embed, tensors, seeds, check)
                with staged_dir(dest) as folder:
                    f = folder / "masks.npz"
                    np.savez_compressed(f, masks=masks)
                    atomic_json(
                        folder / "run.json",
                        dict(
                            task=task,
                            mode=mode,
                            seeds=seeds,
                            trace=trace,
                            sha=digest(f),
                            times=sched.timesteps.tolist(),
                            cut=cut,
                            arms=ARMS,
                            verified=check,
                            vae_slicing=True,
                            device=torch.cuda.get_device_name(),
                            vae=vae.identity,
                            worker=a.slot,
                            code=digest(Path(__file__)),
                        ),
                    )
                print("done", dest.name, task["group"], torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "sweep", "transfer", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--model", default=default_model())
    p.add_argument("--slot", type=int, required=True)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
