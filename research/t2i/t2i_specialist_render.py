"""Cold A and two specialized routes from identical initial noise, with weight-specific text caches."""

import argparse
import time
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, atomic_json, staged_dir, locked
from crisp_qwen.core.hashing import hash_bytes, digest
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_specialists import route, WEIGHTS
from research.t2i.t2i_split_render import BATCH, STEPS, decode_masks, schedule, segment


def cuts(times):
    result = {k: sum(route(k, t) == v for t in times) for k, v in (("E", "base"), ("H", "high"))}
    require(result == {"E": 33, "H": 25}, "Expected original 40-step schedule")
    return result


def weight(root, i, k):
    return root / "weights" / f"{i}-{k}"


def ready(root, i):
    return all((weight(root, i, k) / "complete.json").is_file() for k in ("E", "high", "low"))


def inputs(root, job):
    from safetensors.torch import load_file

    i = job["index"]
    cond = root / "conditions" / str(i)
    require(
        digest(cond / WEIGHTS) == job["weight"] and digest(cond / "text.pt") == job["prompt"],
        "Mismatched frozen conditions",
    )
    adapters = {"base": load_file(str(cond / WEIGHTS), device="cuda")}
    sha = {"base": job["weight"]}
    for k in ("E", "high", "low"):
        folder = weight(root, i, k)
        m = read(folder / "complete.json")
        path = folder / WEIGHTS
        require(
            (m["group"], m["index"], m["arm"], m["weight"]) == (job["group"], i, k, digest(path))
            and m["parent"] == (job["weight"] if k == "E" else None),
            "Wrong specialist",
        )
        adapters[k] = load_file(str(path), device="cuda")
        sha[k] = m["weight"]
    return load_file(str(cond / "text.pt"), device="cuda")["prompt"], adapters, sha


def signature(x):
    import torch

    return [hash_bytes(a) for a in x.contiguous().view(torch.uint8).cpu().numpy()]


def sample(pipe, sched, job, root, verify):
    import torch
    from crisp_qwen.generation.qwen.compat import QwenImage21KVCache

    text, states, sha = inputs(root, job)
    prompt = text.repeat(BATCH, 1, 1)
    net = pipe.transformer
    split = cuts(sched.timesteps.tolist())

    def generators():
        return [torch.Generator(device="cuda").manual_seed(seed) for seed in job["seeds"]]

    x, _ = pipe.prepare_latents(
        None, BATCH, net.config.in_channels, 256, 256, prompt.dtype, "cuda", generators()
    )
    require(signature(x) == job["initial"], "Changed initial latents")

    def prime(name, end):
        copy_adapter(net, states[name])
        kv = QwenImage21KVCache(len(net.transformer_blocks))
        z, clean = segment(net, prompt, x.clone(), sched, 0, end, kv)
        return z, clean, kv

    a, _, cache = prime("base", split["H"])
    require(signature(a) == job["anchor"], "A's high trajectory differs from the archive")
    mid, _ = segment(net, prompt, a.clone(), sched, split["H"], split["E"], cache)
    end, _ = segment(net, prompt, mid.clone(), sched, split["E"], STEPS, cache)
    require(signature(end) == job["control"], "A's end latent differs from the archive")
    images = [decode_masks(pipe, end)]
    traces = dict(initial=job["initial"], A=signature(end), E_branch=signature(mid))
    for method, lower in (("E", "E"), ("H", "low")):
        if method == "H":
            mid, preview, _ = prime("high", split["H"])
            traces["H_branch"] = signature(mid)
        # The disposable first step supplies the *low* adapter's cache. Its output is discarded.
        _, _, cache = prime(lower, 1)
        at = split[method]
        y, _ = segment(net, prompt, mid.clone(), sched, at, STEPS, cache)
        if verify:

            def replace(p, i, t, kw):
                return {"latents": mid.clone()} if i + 1 == at else {}

            ref = pipe(
                prompt_embeds=prompt,
                output_resolution=256,
                height=256,
                width=256,
                num_inference_steps=STEPS,
                true_cfg_scale=1.0,
                generator=generators(),
                callback_on_step_end=replace,
                output_type="latent",
            ).images
            require(torch.equal(y, ref), f"Official callback mismatch {method}")
        images.append(decode_masks(pipe, y))
        traces[method] = signature(y)
    images.append(decode_masks(pipe, preview))
    return np.packbits(np.stack(images), axis=-1), sha, traces


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    root = args.root
    plan = read(root / "conditions/jobs.json")
    assigned = set(args.jobs.read_text().split())
    todo = {r["key"]: r for r in plan["jobs"] if r["key"] in assigned}
    require(
        todo
        and set(todo) == assigned
        and {t["device"] for t in todo.values()} == {torch.cuda.get_device_name()},
        "Wrong device panel",
    )
    model = args.model
    vae = resolve_vae(model)
    pipe = pipeline(QwenImage21Pipeline, model, vae, torch.bfloat16, text_encoder=None)
    pipe.transformer.requires_grad_(False).cuda().eval()
    pipe.vae.requires_grad_(False).cuda().eval()
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    activate(pipe, root / "conditions/0" / WEIGHTS)
    sched, _ = schedule(pipe)
    require(sched.timesteps.tolist() == plan["times"], "Dynamic scheduler changed")
    first = True
    start = time.monotonic()
    print("ready", len(todo), flush=True)
    with torch.inference_mode():
        while todo:
            progress = False
            for key in list(todo):
                task = todo[key]
                dest = root / "results" / key
                if (dest / "full.json").is_file():
                    m = read(dest / "full.json")
                    require(
                        m["job"] == task and m["sha"] == digest(dest / "masks.npz"),
                        "Changed prior result",
                    )
                    del todo[key]
                    continue
                if not ready(root, task["index"]):
                    continue
                with locked(root / "logs" / (key + ".lock")), staged_dir(dest) as tmp:
                    arr, weights, trace = sample(pipe, sched, task, root, first)
                    np.savez_compressed(tmp / "masks.npz", masks=arr)
                    atomic_json(
                        tmp / "full.json",
                        dict(
                            job=task,
                            trace=trace,
                            weights=weights,
                            sha=digest(tmp / "masks.npz"),
                            vae=vae.identity,
                            verified=first,
                            device=torch.cuda.get_device_name(),
                            code=digest(Path(__file__)),
                        ),
                    )
                first = False
                progress = True
                del todo[key]
                print(
                    time.strftime("%T"),
                    "done",
                    key,
                    len(todo),
                    "left",
                    int(time.monotonic() - start),
                    flush=True,
                )
            if not progress and todo:
                require(time.monotonic() - start < 7200, "Weights still missing")
                time.sleep(6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "jobs", "model"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
