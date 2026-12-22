"""Independent fixed-seed generation from locked LoRA diagnostics, with no training."""

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
from research.t2i.t2i_lar import locked, load_csv
from research.t2i.t2i_mask_render import generate
from research.t2i.train_t2i_mask import WEIGHTS
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae

RULES = ("joint", "balanced", "corr", "rank", "slow_joint")
SEED = 37001
N = 32


def confirm_steps(decisions):
    return sorted({500, 1000, *(decisions[k] or 1000 for k in RULES)})


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    plans = locked(args.lock)
    hashes = {(r["group"], int(r["step"])): r["weight"] for r in load_csv(args.lock / "signals.csv")}
    keys = sorted(plans)[args.index :: args.workers]
    inputs = {}
    work = []
    cache = {}
    for group in keys:
        cat = group.split("/")[0]
        if cat in ("grid", "leather"):
            root = args.sweep
            path = root / "staging/probes/probing/training-inputs.pt"
            sha = read(root / "staging/probes/features/receipt.json")["inputs"]
        else:
            root = args.transfer
            path = root / "jobs" / f"{cat}.pt"
            sha = read(path.with_suffix(".json"))["input_sha"]
        require(digest(path) == sha, "Different prompt cache")
        if path not in cache:
            bank = torch.load(path, map_location="cpu", weights_only=True)
            cache[path] = bank.get("alignment", bank)
        inputs[group] = cache[path][group][0].cuda()
        for step in confirm_steps(plans[group]):
            file = root / "weights" / str(step) / group / WEIGHTS
            out = args.out / group / str(step)
            require(digest(file) == hashes[group, step], "Changed checkpoint")
            if out.exists():
                m = read(out / "result.json")
                require(
                    (m["group"], m["weight"], m["step"], m["seed"], m["count"])
                    == (group, hashes[group, step], step, SEED, N),
                    "Wrong previous generation",
                )
            else:
                work.append((group, step, file, out))
    print(len(work), "new batches", flush=True)
    if not work:
        return
    vae = resolve_vae(args.model)
    with torch.inference_mode():
        pipe = pipeline(QwenImage21Pipeline, str(args.model), vae, torch.bfloat16, text_encoder=None)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_slicing()
        pipe.vae.cuda().eval()
        pipe.transformer.cuda().eval()
        params = SimpleNamespace(
            lora_root=None, count=N, seed=SEED, batch=16, cfg=1.0, steps=40, size=256
        )
        for group, step, file, out in work:
            with staged_dir(out) as tmp:
                pipe.load_lora_weights(str(file.parent), adapter_name="check", local_files_only=True)
                pipe.set_adapters("check")
                require(pipe.get_active_adapters() == ["check"], "Wrong adapter")
                rows = generate(pipe, inputs, None, tmp, params, [group])
                require(len(rows) == N and digest(file) == hashes[group, step], "Incomplete batch")
                atomic_json(
                    tmp / "result.json",
                    dict(
                        group=group,
                        step=step,
                        weight=hashes[group, step],
                        vae=vae.identity,
                        device=torch.cuda.get_device_name(),
                        lock=digest(args.lock / "lock.json"),
                        rows=rows,
                        **vars(params),
                    ),
                )
                pipe.unload_lora_weights()
                gc.collect()
            print("saved", group, step, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("sweep", "transfer", "lock", "out", "model"):
        p.add_argument("--" + field, required=True, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    a = p.parse_args()
    require(0 <= a.index < a.workers <= 28, "Invalid partition")
    run(a)
