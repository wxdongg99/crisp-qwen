"""Train independent ZJU LoRAs by default. A named run without --pattern pools the classes."""

import argparse
import gc
import json
import math
import os
import time
import uuid
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from crisp_qwen.data.spec import panel_for
from crisp_qwen.generation.adapters.registry import ADAPTERS
from crisp_qwen.generation.qwen.augment import augmentation_options
from crisp_qwen.core.io import atomic_json, locked, read, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.adapters.compact import initial_sha
from crisp_qwen.generation.qwen.continuation import parent_run
from crisp_qwen.generation.qwen.flow import METRICS, FlowInputs, FlowStep, validate_flow
from crisp_qwen.generation.qwen.views import FLOW, snapshot_steps, validate_manifest
from crisp_qwen.generation.qwen.batches import schedule_sha, training_schedule
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.geometry import LATENT_CHANNELS, TARGET_TOKENS
from crisp_qwen.core.records import identify
from crisp_qwen.generation.checkpoint import restore, snapshot
from crisp_qwen.generation.qwen.condition import adamw_parameters
from crisp_qwen.generation.qwen.vae import add_vae, default_model, resolve_vae


def pending_run(folder):
    """Recognize only pre-commit files. A broken pointer or orphan snapshot needs inspection."""
    allowed = {".train.lock", "config.json", "run.json", "base.json", "parent_validation.json"}
    require(folder.is_dir() and not folder.is_symlink(), f"Unsafe run directory: {folder}")
    names = set()
    for item in folder.iterdir():
        require(
            item.name in allowed and item.is_file() and not item.is_symlink(),
            f"Unexpected file before first snapshot: {item}",
        )
        names.add(item.name)
    configured = "config.json" in names
    require(configured or names <= {".train.lock"}, f"Missing run configuration in {folder}")
    require(not {"base.json", "parent_validation.json"} <= names, f"Ambiguous baseline in {folder}")
    return configured


def training_jobs(args):
    """Resolve all destinations before training. Never silently replace an existing class."""
    parent = getattr(args, "extend_from", None)
    if parent is not None and (not args.pattern or args.smoke):
        raise ValueError("Use --extend-from with one --pattern and a non-smoke run")
    labels = CLASSES if args.pattern is None and args.name is None else [args.pattern]
    jobs = []
    saved = []
    for label in labels:
        a = argparse.Namespace(**vars(args))
        a.pattern = label
        a.name = label if args.name is None else args.name
        if Path(a.name).name != a.name or a.name in ("", ".", ".."):
            raise ValueError("Use a run name")
        if a.name in CLASSES and a.name != label:
            raise ValueError("Use --pattern for a pattern folder")
        out = a.root / a.name
        a.resume = args.resume and out.exists()
        # Reuse signed options when present even if there is no optimizer state to restore.
        a.restart = a.resume and not (out / "latest").is_file()
        if a.restart:
            a.resume = pending_run(out)
        if a.resume:
            cfg = read(out / "config.json")
            if cfg.get("pattern") != label:
                raise ValueError(f"Unexpected target pattern in {out}")
            saved.append(cfg)
        elif out.exists() and not a.restart:
            raise FileExistsError(out)
        jobs.append(a)
    if args.resume and not saved and not any(j.restart for j in jobs):
        raise ValueError("No committed snapshot to resume")

    # Keep the signed schedule for old runs, including pre-default per-pattern tails.
    prior = saved[0] if saved else {}
    tune = args.tune or prior.get("tune", "lora")
    steps = args.steps if args.steps is not None else prior.get("steps")
    if steps is None:
        steps = FLOW["steps"]
        if tune == "lora" and labels[0] is not None:
            steps, remainder = divmod(steps, len(CLASSES))
            if remainder:
                raise ValueError("Uneven default LoRA budget: specify --steps per pattern")
    if any(c.get("tune", "lora") != tune or c["steps"] != steps for c in saved):
        raise ValueError("Requested adapter or step budget conflicts with saved runs")
    private_rank = getattr(args, "private_rank", None)
    if private_rank is None:
        private_rank = prior.get("private_rank")
    if private_rank is not None:
        require(hasattr(ADAPTERS[tune], "private_rank"), "--private-rank requires --tune lora_routed")
        require(
            all(c.get("private_rank") == private_rank for c in saved), "Private rank changed on resume"
        )
    probability = args.augment_probability
    if probability is None:
        probability = prior.get("augment_probability")
    if any(c.get("augment_probability") != probability for c in saved):
        raise ValueError("Changed augmentation probability on resume")
    for job in jobs:
        job.private_rank = private_rank
        job.augment_probability = probability
        job.tune, job.steps = tune, steps
    return jobs


def log_device_memory(job, phase):
    """Track live tensors and caching allocator reservations across independent models."""
    if torch.cuda.is_available():
        print(
            "cuda_memory",
            job.name,
            phase,
            "allocated_bytes",
            torch.cuda.memory_allocated(),
            "reserved_bytes",
            torch.cuda.memory_reserved(),
            flush=True,
        )


def run(args):
    jobs = training_jobs(args)
    for job in jobs:
        print("plan", job.name, job.pattern or "shared", job.tune, job.steps, flush=True)
    # cuBLAS retains workspaces per CUDA stream. Reuse only this stream across jobs,
    # keeping graphs, trainable parameters and optimizer states local to each model.
    capture_stream = torch.cuda.Stream() if len(jobs) > 1 and torch.cuda.is_available() else None
    for job in jobs:
        log_device_memory(job, "before")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        run_one(job, capture_stream=capture_stream)
        # Drop references held by hooks and CUDA graphs before loading another DiT.
        gc.collect()
        torch.cuda.empty_cache()
        log_device_memory(job, "after")


def run_one(a, *, capture_stream=None):
    adapter = ADAPTERS[a.tune](a)
    if a.lr is None:
        a.lr = adapter.default_lr
    if (
        a.steps < 1
        or not math.isfinite(a.lr)
        or a.lr <= 0
        or (a.stop_after is not None and a.stop_after < 1)
    ):
        raise ValueError("Use positive steps and a finite positive learning rate")
    out = a.root / a.name
    out.mkdir(exist_ok=a.resume or a.restart)
    with locked(out / ".train.lock"):
        if a.restart:
            require(pending_run(out) == a.resume, f"Run changed during startup: {out}")
            print("restart before first snapshot", a.name, flush=True)
        train(a, out, adapter, capture_stream=capture_stream)


def load_cache(a):
    root = a.root
    viewpath = root / "inputs/views.json"
    views = read(viewpath)
    n = validate_manifest(views)
    if views.get("projection") == "area":
        require(
            a.objective == "global" and a.tune == "lora",
            "Area coverage is diagnostic only for global LoRA",
        )
    if "unit" in views:
        require(a.tune == "lora" and a.pattern is None, "Use --name for a single defect cache")
    if "steps_per_pattern" in views:
        limit = views["steps_per_pattern"] * (1 if a.pattern or "unit" in views else len(CLASSES))
        if a.seed != views["seed"] or a.steps > limit:
            raise ValueError("Rebuild CRISP views for this seed and step budget")
    features = root / "features.safetensors"
    vae = resolve_vae(a.model, a.vae)
    with safe_open(features, framework="pt") as f:
        vae.check_cache(f.metadata())
        if f.metadata()["views_sha"] != digest(viewpath) or f.metadata()["model"] != a.model:
            raise ValueError("Cache and source mismatch")
        caption = f.metadata().get("prompt")
        parent = f.metadata().get("parent")
    bank = load_file(str(features))
    if (parent is not None) != ("row_ids" in bank) or (parent is not None) != (
        getattr(a, "extend_from", None) is not None
    ):
        raise ValueError("A continuation cache and --extend-from must be used together")
    expected = len(bank["row_ids"]) if parent else n + len(panel_for(views).val)
    if tuple(bank["target"].shape) != (expected, TARGET_TOKENS, LATENT_CHANNELS):
        raise ValueError("Unexpected cache")
    return (
        views,
        bank,
        caption,
        dict(
            cache_sha=digest(features),
            views_sha=digest(viewpath),
            vae=vae.identity,
            parent=json.loads(parent) if parent else None,
        ),
    )


def training_config(a, out, adapter, settings, source, initial, streams, opt):
    order, schedule, stream = streams
    config = dict(
        steps=a.steps,
        lr=a.lr,
        seed=a.seed,
        optimizer="Muon" if a.optimizer == "muon" else "AdamW",
        wd=0.0001,
        objective=a.objective,
        smoke=a.smoke,
        model=a.model,
        initial=initial,
        cache_sha=source["cache_sha"],
        views_sha=source["views_sha"],
        schedule_sha=schedule_sha(order, schedule, stream, a.pattern),
        noise="torch.cuda.Generator seed=10000000*seed+zero_based_step",
        validation_indices=FLOW["validation_indices"],
        torch_version=str(torch.__version__),
        eager=adapter.eager,
    )
    config.update(settings)
    if a.pattern:
        config.update(pattern=a.pattern, stream="mixed-prefix-v1")
    if adapter.base is not None:
        config["run_id"] = read(out / "config.json")["run_id"] if a.resume else uuid.uuid4().hex
    if not a.resume or "vae" in read(out / "config.json"):
        config.update(vae=source["vae"], tune=a.tune)
    if a.optimizer == "muon":
        config["muon"] = {
            k: opt.defaults[k] for k in ("momentum", "nesterov", "ns_steps", "adjust_lr_fn")
        }
    return config


def log_step(history, begin, start):
    k = len(history)
    print(
        "step",
        k,
        "mean50",
        round(sum(x["objective"] for x in history[-50:]) / min(50, k), 6),
        "sec/step",
        round((time.monotonic() - begin) / (k - start), 4),
        "MiB",
        int(torch.cuda.max_memory_allocated() / 2**20),
        flush=True,
    )


def train(a, out, adapter, *, capture_stream=None):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(a.seed)
    views, bank, caption, source = load_cache(a)
    rows = views["rows"]
    panel = panel_for(views)
    augmentation = augmentation_options(views, a.augment_probability)
    order, schedule, stream = training_schedule(
        rows, views["views"], a.steps, a.seed, a.pattern, panel=panel, **augmentation
    )
    data = FlowInputs(a.model, bank)

    net, params, settings = adapter.attach(bank, caption)
    adapter.bind_inputs(data, views, params, settings)
    settings.update({k: views[k] for k in ("unit", "projection") if k in views})
    trainable = list(params.values())
    initial = initial_sha(params)
    if not a.resume or "trainable_tensors" in read(out / "config.json"):
        settings.update(trainable_tensors=len(params))
    if a.optimizer == "muon":
        from importlib import import_module

        LoRAMuon = import_module("crisp_qwen.generation.adapters.muon").LoRAMuon

        opt = LoRAMuon(trainable, lr=a.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(
            adamw_parameters(params, a.projection_lr), lr=a.lr, weight_decay=1e-4, fused=True
        )
    flow = FlowStep(net, bank, a.objective, capture_stream=capture_stream)
    settings.update(augmentation)
    config = training_config(a, out, adapter, settings, source, initial, (order, schedule, stream), opt)
    if source.get("parent"):
        old, lineage = parent_run(
            a.extend_from, config, views, (order, schedule, stream), bank, source["parent"]
        )
        config["parent"] = lineage
    identify(out, "train", config, "config.json", a.resume)
    if a.resume and not a.restart:
        history = restore(out, config, params, opt)
    elif source.get("parent"):
        history = restore(a.extend_from, old, params, opt)
    else:
        history = []
    print("ready", a.name, "initial", initial[:12], "resume", len(history), flush=True)
    end = min(a.stop_after or a.steps, a.steps)
    if len(history) >= end:
        return

    def train_batch(j):
        seed = 10_000_000 * a.seed + stream[j]
        return adapter.condition(data(order[j], schedule[j], seed, buffers=flow.fixed), seed)

    first_check = adapter.prepare(flow, train_batch(len(history)), trainable)
    torch.cuda.empty_cache()

    def validate():
        return validate_flow(flow, data, rows, config["validation_indices"], a.pattern, panel=panel)

    if (not a.resume or a.restart) and not a.smoke:
        baseline = validate()
        key = "parent_validation" if source.get("parent") else "base"
        path = out / f"{key}.json"
        if a.restart and path.exists():
            require(read(path) == baseline, f"Initial validation changed in {out}")
        else:
            atomic_json(path, baseline)
        print("baseline" if key == "base" else key, baseline["mean"], flush=True)
    start = len(history)
    checkpoints = set(snapshot_steps(end, adapter.schedule))
    begin = time.monotonic()
    for j in range(start, end):
        k = j + 1
        values = flow(train_batch(j))
        adapter.after_backward()
        if j == start and first_check:
            first_check()
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, foreach=True)
        # One host read for both the fail-fast check and logging, before changing weights.
        values = torch.cat([values, grad[None]]).tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"nonfinite step {k}")
        opt.step()
        i = order[j]
        record = dict(
            step=k,
            view=i,
            key=rows[i]["key"],
            index=schedule[j],
            **dict(zip((*METRICS, "grad"), values)),
        )
        if a.pattern is not None:
            record["source_step"] = stream[j] + 1
        history.append(record)
        if k % 50 == 0 or k == start + 1 or k == end:
            log_step(history, begin, start)
        if k in checkpoints:
            metrics = validate() if not a.smoke else dict(mean={})
            snapshot(out, net, params, opt, k, config, metrics, history, adapter.base)
    print("completed", end, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", help="Name a shared run, or rename a single --pattern run")
    p.add_argument("--model", default=default_model())
    p.add_argument("--objective", choices=["global", "lfp"], default="global")
    p.add_argument(
        "--steps",
        type=int,
        help="Updates per model. Independent LoRA divides the default budget equally.",
    )
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument(
        "--pattern",
        choices=CLASSES,
        help="Train only this pattern. Without --name or --pattern train all patterns separately.",
    )
    p.add_argument(
        "--storage", choices=["compact", "full"], help="Per-pattern tail runs default to compact storage"
    )
    p.add_argument(
        "--tune",
        choices=ADAPTERS,
        help="Defaults to LoRA. Use --name for shared training with lora_routed or lora_tokens.",
    )
    p.add_argument(
        "--no-spatial", action="store_true", help="Omit the target mask projection in the tail ablation"
    )
    p.add_argument(
        "--text-noise", type=float, default=0.0, help="Fraction of per-user-token RMS, training only"
    )
    p.add_argument(
        "--projection-lr", type=float, help="Optional separate LR for the zero-initialized projection"
    )
    p.add_argument(
        "--private-rank", type=int, help="Rank of each fabric branch for lora_routed (default 2)"
    )
    p.add_argument("--lr", type=float, help="Defaults to 5e-6 for tail and 1e-4 for LoRA")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument(
        "--augment-probability",
        type=float,
        metavar="P",
        help="Use a subset of the prepared crisp-v2 visits. Defaults to the cache probability or saved run.",
    )
    p.add_argument("--eager", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--extend-from",
        type=Path,
        help="Verified completed per-pattern LoRA folder for a longer continuation cache",
    )
    p.add_argument("--stop-after", type=int)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(parse_args())
