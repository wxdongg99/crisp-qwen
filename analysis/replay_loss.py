"""Replay FP32 ZJU LoRAs on a single GPU with the exact frozen validation tensors."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from crisp_qwen.generation.adapters.registry import restore_weights
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.compact import initial_sha
from crisp_qwen.generation.qwen.flow import FlowInputs, FlowStep, model_with_lora, validate_flow
from crisp_qwen.generation.qwen.views import snapshot_steps, validate_manifest
from crisp_qwen.data.zju.cohort_ids import CLASSES, VALIDATION
from crisp_qwen.generation.qwen.vae import resolve_vae


def validation_bank(reference, views, model, vae):
    with safe_open(reference, framework="pt") as archive:
        meta = archive.metadata()
        vae.check_cache(meta)
        require(meta["model"] == model, "Validation model changed")
        ids = json.loads(meta["indices"])
        require(
            ids[-VALIDATION:] == list(range(ids[-1] + 1 - VALIDATION, ids[-1] + 1)),
            "Changed reference rows",
        )
        bank = {}
        for key in archive.keys():
            value = archive.get_tensor(key)
            if key != "img_mask":
                require(len(value) == len(ids), "Unexpected reference length")
                value = value[-VALIDATION:].clone()
            bank[key] = value
    validate_manifest(views)
    require(len(views["rows"]) >= ids[-1] + 1, "Reference not contained in extended cohort")
    return bank, meta


def cases(root, pattern, probability, steps):
    parent = root / f"parent{probability}" / pattern
    run = root / "runs" / pattern / f"aug{probability}"
    start = read(parent / "config.json")["steps"]
    require(steps > start, "An extension must exceed the original budget")
    for step in [start, *[s for s in snapshot_steps(steps) if s > start]]:
        folder = parent if step == start else run
        yield folder / f"step-{step:05}", step


def evaluate(directory, step, pattern, probability, engine, meta, exact):
    config = read(directory.parent / "config.json")
    receipt = read(directory / "validation.json")
    state_path = directory / "state.pt"
    require(
        receipt["step"] == step == receipt["history_length"]
        and digest(state_path) == receipt["state_sha"],
        "Checkpoint digest or step changed",
    )
    source = config.get("parent", config)
    require(
        source["cache_sha"] == meta["source_sha"] and source["views_sha"] == meta["views_sha"],
        "Not the original validation bank",
    )
    flow, data, params, rows, initial = engine
    require(
        config["pattern"] == pattern
        and config["tune"] == "lora"
        and config["augment_probability"] == probability / 100
        and config["initial"] == initial
        and config["objective"] == "global"
        and config["model"] == meta["model"]
        and config["vae"] == json.loads(meta["vae"]),
        "Changed run identity",
    )
    state = torch.load(state_path, weights_only=True, map_location="cpu", mmap=True)
    require(state["config"] == config and state["step"] == step, "Checkpoint config changed")
    restore_weights(directory, state, params, receipt)
    result = validate_flow(flow, data, rows, config["validation_indices"], pattern)
    original = receipt["metrics"]
    require(
        [(v["key"], v["index"]) for v in result["records"]]
        == [(v["key"], v["index"]) for v in original["records"]],
        "Changed panel",
    )
    if "parent" not in config or pattern in exact:
        require(result == original, "Same-hardware replay diverged")
    return dict(
        step=step,
        pattern=pattern,
        probability=probability,
        state_sha=receipt["state_sha"],
        history_sha=digest(directory / "train.jsonl"),
        original=original["mean"],
        metrics=result,
    )


def replay(args):
    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    root = args.root
    views = read(root / "master/inputs/views.json")
    ref = root / "import/reference.safetensors"
    bank, meta = validation_bank(ref, views, args.model, resolve_vae(args.model))
    require(
        digest(ref) == read(root / "checks/anchors.json")["reference"], "Validation cache digest changed"
    )
    data = FlowInputs(args.model, bank)
    model, params = model_with_lora(args.model)
    engine = (
        FlowStep(model, bank, "global"),
        data,
        params,
        views["rows"][-VALIDATION:],
        initial_sha(params),
    )
    pending = [
        (path, step, pattern, prob)
        for pattern in CLASSES
        for prob in (80, 100)
        for path, step in cases(root, pattern, prob, views["steps_per_pattern"])
    ]
    pending.sort(key=lambda item: item[1])
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        reference_sha=digest(ref),
        source_sha=meta["source_sha"],
        total=len(pending),
        results=[],
    )
    deadline = time.monotonic() + args.wait
    while pending:
        for job in pending.copy():
            folder, step, pat, pc = job
            if not (folder / "train.jsonl").exists():
                continue
            result = evaluate(folder, step, pat, pc, engine, meta, args.exact)
            report["results"].append(result)
            pending.remove(job)
            atomic_json(args.output, report)
            print(len(report["results"]), pat, pc, step, result["metrics"]["mean"]["global"], flush=True)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing {len(pending)} snapshots, including {pending[0][0]}")
            time.sleep(6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--wait", type=int, default=0, help="Maximum seconds to wait for pending snapshots")
    p.add_argument(
        "--exact",
        choices=CLASSES,
        nargs="*",
        default=[],
        help="Require these continuation traces to match exactly",
    )
    replay(p.parse_args())
