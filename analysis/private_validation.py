"""Hold a shared LoRA fixed and test correct, disabled and rotated fabric adapters."""

import argparse
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors import safe_open

from token_validation import summarize
from crisp_qwen.generation.adapters.registry import restore_weights
from crisp_qwen.core.io import atomic_json, read, require, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.compact import initial_sha
from crisp_qwen.generation.qwen.flow import FlowInputs, FlowStep, model_with_lora, validate_flow
from crisp_qwen.generation.qwen.views import validate_manifest
from crisp_qwen.data.zju.cohort_ids import CLASSES, VALIDATION
from crisp_qwen.generation.qwen.vae import resolve_vae


def reference_model(config, folder, receipt):
    """Use ordinary resident PEFT adapters to independently replay the captured training path."""
    torch.manual_seed(config["seed"])
    net, params = model_with_lora(config["model"])
    require(initial_sha(params) == config["lora_initial"], "Shared LoRA initialization changed")
    for name in CLASSES:
        net.add_adapter(
            LoraConfig(
                r=config["private_rank"],
                lora_alpha=config["private_alpha"],
                lora_dropout=0.0,
                init_lora_weights="gaussian",
                target_modules=list(net.peft_config["default"].target_modules),
            ),
            adapter_name=name,
        )
    for name, p in net.named_parameters():
        if name.rsplit(".", 2)[-2] in CLASSES:
            p.data = p.data.float()
            params[name] = p
    file = folder / "state.pt"
    require(digest(file) == receipt["state_sha"], "Changed training state")
    state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
    require(config == state["config"] and state["step"] == receipt["step"], "Wrong checkpoint")
    restore_weights(folder, state, params, receipt)
    return net


def route(net, rows, rotation):
    selected = None

    def select(index):
        nonlocal selected
        origin = rows[index]["key"].split("_", 1)[0]
        label = (
            CLASSES[(CLASSES.index(origin) + rotation) % len(CLASSES)] if rotation is not None else None
        )
        names = ["default", label] if label else ["default"]
        if selected != names:
            net.set_adapter(names)
            selected = names

    return select


def probe(folder, out):
    config = read(folder.parent / "config.json")
    require(
        config["tune"] == "lora_routed" and config["objective"] == "global", "Need routed global training"
    )
    root = folder.parent.parent
    viewpath = root / "inputs/views.json"
    file = root / "features.safetensors"
    require(
        digest(file) == config["cache_sha"] and digest(viewpath) == config["views_sha"], "Cache changed"
    )
    views = read(viewpath)
    validate_manifest(views)
    rows = views["rows"][-VALIDATION:]
    with safe_open(file, framework="pt") as f:
        resolve_vae(config["model"], config["vae"]["kind"]).check_cache(f.metadata())
        bank = {
            k: f.get_tensor(k) if k == "img_mask" else f.get_tensor(k)[-VALIDATION:] for k in f.keys()
        }
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    receipt = read(folder / "validation.json")
    net = reference_model(config, folder, receipt)
    data = FlowInputs(config["model"], bank)
    flow = FlowStep(net, bank, config["objective"])
    variants = {"correct": 0, "original": None, **{f"rotate_{n}": n for n in range(1, len(CLASSES))}}
    results = {}
    for name, offset in variants.items():
        data.select_row = route(net, rows, offset)
        results[name] = validate_flow(flow, data, rows, config["validation_indices"])
        print(name, results[name]["mean"], flush=True)
    require(results["correct"] == receipt["metrics"], "Direct PEFT validation diverged")
    samples, stats = summarize(results)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "private-validation.csv", samples)
    atomic_json(
        out / "private-validation.json",
        dict(
            stats,
            step=receipt["step"],
            state_sha=receipt["state_sha"],
            original="shared component of this checkpoint with private adapters disabled",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    probe(**vars(parser.parse_args()))
