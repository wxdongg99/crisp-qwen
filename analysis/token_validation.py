"""Measure the effect of the four input tokens while keeping one FP32 LoRA fixed."""

import argparse
import gc
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image
from safetensors import safe_open

from crisp_qwen.generation.adapters.registry import restore_weights
from crisp_qwen.core.io import atomic_json, read, require, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.compact import initial_sha
from crisp_qwen.generation.qwen.flow import FlowInputs, FlowStep, model_with_lora, validate_flow
from crisp_qwen.generation.adapters.joint import PREFIX, check_tokens
from crisp_qwen.generation.qwen.views import validate_manifest
from crisp_qwen.core.images import mark
from crisp_qwen.data.zju.pairs import prompt_for
from crisp_qwen.data.zju.cohort_ids import CLASSES, VALIDATION
from crisp_qwen.generation.adapters.tokens import FabricTokens
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae


@torch.no_grad()
def encode(folder, config, receipt, views, bank, vae):
    """Replay the upstream encoder. Only the 'pattern' lookup changes, never the class digits."""
    parent = folder.parent.parent
    arrays = parent / "inputs/views.npz"
    require(digest(arrays) == views["arrays_sha256"], "Changed inputs")
    pipe = pipeline(QwenImage21Pipeline, config["model"], vae, torch.bfloat16, transformer=None)
    pipe.text_encoder.eval().requires_grad_(False).cuda()
    hook = FabricTokens(pipe, check_tokens(folder, receipt))
    require(hook.token_id == config["fabric_token_id"], "Different pattern subword")
    names = ["correct", "original", *[f"rotate_{i}" for i in range(1, len(CLASSES))]]
    prompts = {k: torch.empty_like(bank["prompt"]) for k in names}
    with np.load(arrays) as inputs:
        images, masks = inputs["target"][-VALIDATION:], inputs["mask"][-VALIDATION:]
    try:
        for i, row in enumerate(views["rows"][-VALIDATION:]):
            label = row["key"].split("_", 1)[0]
            require(row["caption"] == prompt_for(label), "Changed instruction")
            shift = CLASSES.index(label)
            image = mark(Image.fromarray(images[i]), masks[i])
            for name in names:
                offset = int(name.split("_")[1]) if name.startswith("rotate_") else 0
                hook.label = None if name == "original" else CLASSES[(shift + offset) % len(CLASSES)]
                e, mask, pad = pipe.encode_prompt(row["caption"], image=[image], device="cuda:0")
                require(
                    mask is None and torch.equal(pad.cpu(), bank["img_mask"][:, : pad.shape[1]]),
                    "Changed image slots",
                )
                prompts[name][i].copy_(e[0])
    finally:
        hook.handle.remove()
    require(torch.equal(prompts["original"], bank["prompt"]), "Frozen prompt changed")
    return prompts


def summarize(results):
    by_label = {}
    rows = []
    for j, record in enumerate(results["correct"]["records"]):
        row = dict(key=record["key"], index=record["index"])
        for name, metrics in results.items():
            other = metrics["records"][j]
            require(
                (other["key"], other["index"]) == (row["key"], row["index"]), "Changed validation draws"
            )
            row[name] = other["global"]
        rows.append(row)
    for key in sorted({r["key"] for r in rows}):
        by_label[key] = {name: mean(r[name] for r in rows if r["key"] == key) for name in results}
    wrong = [k for k in results if k.startswith("rotate_")]
    stats = dict(
        means={k: v["mean"] for k, v in results.items()},
        mismatched={f: mean(results[k]["mean"][f] for k in wrong) for f in results["correct"]["mean"]},
        per_image=by_label,
        better_than_original=sum(x["correct"] < x["original"] for x in by_label.values()),
        best_of_four=sum(x["correct"] < min(x[k] for k in wrong) for x in by_label.values()),
    )
    return rows, stats


def probe(folder, out):
    cfg = read(folder.parent / "config.json")
    require(cfg["tune"] == "lora_tokens" and cfg["objective"] == "global", "Need joint global training")
    root = folder.parent.parent
    viewpath = root / "inputs/views.json"
    views = read(viewpath)
    validate_manifest(views)
    receipt = read(folder / "validation.json")
    file = root / "features.safetensors"
    require(digest(file) == cfg["cache_sha"] and digest(viewpath) == cfg["views_sha"], "Cache changed")
    vae = resolve_vae(cfg["model"], cfg["vae"]["kind"])
    with safe_open(file, framework="pt") as cache:
        vae.check_cache(cache.metadata())
        bank = {
            k: cache.get_tensor(k).clone()
            if k == "img_mask"
            else cache.get_tensor(k)[-VALIDATION:].clone()
            for k in cache.keys()
        }
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    prompts = encode(folder, cfg, receipt, views, bank, vae)
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(cfg["seed"])
    data = FlowInputs(cfg["model"], bank)
    net, params = model_with_lora(cfg["model"])
    require(initial_sha(params) == cfg["lora_initial"], "Different base LoRA")
    for label in CLASSES:
        params[PREFIX + label] = torch.nn.Parameter(torch.zeros(cfg["token_dim"]))
    state_file = folder / "state.pt"
    require(digest(state_file) == receipt["state_sha"], "Invalid checkpoint")
    state = torch.load(state_file, map_location="cpu", weights_only=True, mmap=True)
    require(state["config"] == cfg and state["step"] == receipt["step"], "Wrong model or step")
    restore_weights(folder, state, params, receipt)
    flow = FlowStep(net, bank, cfg["objective"])
    results = {}
    for name, prompt in prompts.items():
        bank["prompt"] = prompt
        results[name] = validate_flow(flow, data, views["rows"][-VALIDATION:], cfg["validation_indices"])
        print(name, results[name]["mean"], flush=True)
    require(results["correct"] == receipt["metrics"], "Replayed FP32 joint validation differs")
    rows, stats = summarize(results)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "token-probe.csv", rows)
    atomic_json(
        out / "token-probe.json",
        dict(stats, step=state["step"], state_sha=receipt["state_sha"], draws=len(rows)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    probe(a.folder, a.out)
