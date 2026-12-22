"""Replay fixed validation draws for archived MVTec and VisA T2I LoRAs, without updating weights."""

import argparse
from pathlib import Path
import csv

from crisp_qwen.core.io import require, atomic_json, read
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae, default_model
from research.t2i.t2i_validation import fixed_input, velocity_error, evaluating, references
from research.t2i.t2i_probe import factors
from research.t2i.t2i_dense_probe import activate
from research.t2i.train_t2i_mask import WEIGHTS


SEEDS = (600000, 610000, 620000, 630000)


def inputs(work, proto, g, idx):
    import torch

    if "panels" in proto:
        category = g.split("/")[0]
        panel = work / "panels" / category
        cache = work / "jobs" / (category + ".pt")
        receipt = read(cache.with_suffix(".json"))
        require(
            digest(panel / "manifest.json")
            == receipt["manifest"]
            == proto["panels"][category]["manifest"]
            and digest(cache) == receipt["input_sha"],
            "Invalid transfer cache",
        )
        prompts = torch.load(cache, map_location="cpu", weights_only=True)["alignment"]
        stored = read(work / "post/weights.json")
        hashes = {s: stored[f"{g}/{s}"] for s in proto["saved"]}
    else:
        panel = work / "inputs/panel"
        folder = work / "staging/probes"
        cache = folder / "probing/training-inputs.pt"
        receipt = read(folder / "features/receipt.json")
        require(
            digest(panel / "manifest.json") == receipt["panel"] == proto["panel"]
            and digest(cache) == receipt["inputs"]
            and not receipt["reference"],
            "Mismatched prompts",
        )
        prompts = torch.load(cache, map_location="cpu", weights_only=True)
        file = folder / "features" / f"{idx}.csv"
        require(digest(file) == receipt["files"][str(idx)], "Changed training receipt")
        with file.open() as f:
            hashes = {int(r["step"]): r["weight"] for r in csv.DictReader(f) if r["group"] == g}
    meta, raw, ids = references(panel)
    require(
        len(ids[g]) == 3 and not set(ids[g]) & set(meta["groups"][g]["support"]),
        "Invalid reference split",
    )
    return digest(panel / "manifest.json"), raw, ids[g], hashes, prompts[g][0]


def run(work, out, model, repeat):
    import torch
    from diffusers import QwenImage21Pipeline

    proto = read(work / "protocol.json")
    seeds = SEEDS if repeat else SEEDS[:1]
    vae = resolve_vae(model)
    pipe = pipeline(QwenImage21Pipeline, model, vae, torch.bfloat16, text_encoder=None)
    pipe.vae.requires_grad_(False).cuda().eval()
    net = pipe.transformer.requires_grad_(False).cuda().eval()
    first = work / "weights/100" / proto["labels"][0] / WEIGHTS
    activate(pipe, first)
    with torch.inference_mode():
        for i, g in enumerate(proto["labels"]):
            dest = out / (g.replace("/", "-") + ".json")
            require(not dest.exists(), f"Existing result {dest}")
            panel, raw, ids, hashes, prompt = inputs(work, proto, g, i)
            batches = [fixed_input(pipe, raw[j], j, noise_seed=seed) for seed in seeds for j in ids]
            emb = prompt.cuda()
            results = []
            for step in proto["steps"] if repeat else proto["saved"]:
                path = work / "weights" / str(step) / g / WEIGHTS
                sha = digest(path)
                require(sha == hashes[step], "Changed adapter")
                for name, a, b in factors(path):
                    mod = net.get_submodule(name)
                    require(
                        mod.active_adapters == ["probe"]
                        and mod.scaling["probe"] == 1
                        and not mod.disable_adapters,
                        "Invalid route",
                    )
                    mod.lora_A["probe"].weight.copy_(a)
                    mod.lora_B["probe"].weight.copy_(b)
                with evaluating(net):
                    loss = torch.stack([velocity_error(net, emb, b).mean(1) for b in batches])
                if repeat:
                    loss = loss.reshape(len(seeds), 3, 4)
                require(
                    tuple(loss.shape) == ((len(seeds), 3, 4) if repeat else (3, 4))
                    and loss.isfinite().all(),
                    "Invalid replay matrix",
                )
                results.append(dict(step=step, weight=sha, loss=loss.tolist()))
            atomic_json(
                dest,
                dict(
                    group=g,
                    ids=ids,
                    seeds=seeds,
                    panel=panel,
                    results=results,
                    vae=vae.identity,
                    device=torch.cuda.get_device_name(),
                ),
            )
            print(g, len(results), float(loss.mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", default=default_model())
    p.add_argument("--repeat", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.sweep, args.out, args.model, args.repeat)
