"""Branch-by-branch LAR from fixed, training-only mask probes at 10-update intervals."""

import argparse
import time
from pathlib import Path
import numpy as np

from research.t2i.t2i_dense_train import STEPS
from research.t2i.t2i_probe import observe, install, alignment, valid_grid
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_spectra import Changes
from research.t2i.t2i_validation import on_device
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest

LEVELS = ("875", "625", "375", "125")
BANDS = ("early", "mid", "late")


def collapse(mat, bands):
    require(
        mat.shape == (32, 4, 4) and np.isfinite(mat).all() and np.min(mat) >= 0 and np.max(mat) <= 1,
        "Invalid LAR grid",
    )
    require(
        len(bands) == 3 and [i for a, b in bands for i in range(a, b + 1)] == list(range(32)),
        "Missing or duplicated layers",
    )
    out = {}
    prefixes = [("total", mat)] + [(name, mat[a : b + 1]) for name, (a, b) in zip(BANDS, bands)]
    for name, part in prefixes:
        out[name] = float(part.mean())
        for j, k in enumerate("qkvo"):
            prefix = name + "_" + k
            out[prefix] = float(part[:, j].mean())
            for n, sigma in enumerate(LEVELS):
                out[prefix + "_" + sigma] = float(part[:, j, n].mean())
    return out


def load_support(work, idx, case, device="cuda"):
    import torch

    meta = read(work / "support/check.json")[str(idx)]
    path = work / "support" / f"{idx}.pt"
    require(meta["group"] == case["group"] and digest(path) == meta["sha"], "Wrong training cache")
    inputs = on_device(
        {idx: torch.load(path, weights_only=True, map_location="cpu")}, [idx], device=device
    )[idx]
    require(
        len(inputs[1]) == case["images"]
        and all(valid_grid(t.tolist(), s.tolist()) and len(mask) == 256 for _, mask, t, s in inputs[1]),
        "Invalid fixed inputs",
    )
    return inputs


def stage(work, label, step, timeout=2400):
    folder = work / "weights" / label / str(step)
    info = folder / "stage.json"
    end = time.monotonic() + timeout
    while not info.is_file() and time.monotonic() < end:
        time.sleep(2)
    r = read(info)
    require(
        (r["group"], r["step"], r["sha"]) == (label, step, digest(folder / WEIGHTS)),
        "Mismatched checkpoint",
    )
    return folder / WEIGHTS, r


def activate(pipe, path):
    pipe.load_lora_weights(str(path.parent), adapter_name="probe", local_files_only=True)
    pipe.set_adapters("probe")
    require(pipe.get_active_adapters() == ["probe"], "Inactive adapter")
    pipe.transformer.requires_grad_(False).eval()


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    p = read(args.work / "plan.json")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    tasks = []
    for idx in args.indices:
        case = p["cases"][idx]
        inputs = load_support(args.work, idx, case)
        label = case["group"]
        trace = Changes()
        rows = [dict(weight="base", layers=[], **observe(net, inputs, trace, 0))]
        tasks.append((label, inputs, trace, rows))
    activate(pipe, stage(args.work, tasks[0][0], 10)[0])
    with torch.inference_mode():
        for step in STEPS:
            for label, inputs, trace, rows in tasks:
                path, r = stage(args.work, label, step)
                with install(net, path) as items:
                    obs = observe(net, inputs, trace, step)
                layers = alignment(items, len(inputs[1]))
                mat = np.array([item["lar"] for item in layers]).reshape(32, 4, 4)
                rows.append(
                    dict(weight=r["sha"], layers=layers, bands=collapse(mat, p["block_bands"]), **obs)
                )
                if step % 100 == 0:
                    file = args.work / "probes" / (label.replace("/", "-") + f"-{step}.json")
                    chunk = rows if step == 100 else rows[-10:]
                    atomic_json(
                        file, dict(group=label, end=step, device=torch.cuda.get_device_name(), rows=chunk)
                    )
                    print("probes", label, step, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    run(parser.parse_args())
