"""After training, replay held-out MSE and measure the separate restart from original step 600."""

import argparse
from pathlib import Path
import numpy as np
from research.t2i.t2i_dense_train import STEPS
from research.t2i.t2i_probe import observe, install, alignment
from research.t2i.t2i_dense_probe import stage, activate, collapse, load_support
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_validation import evaluating, fixed_input, velocity_error
from research.t2i.t2i_spectra import Changes
from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import resolve_vae, pipeline


def check_split(train, val):
    require(
        train and len(set(val)) == len(val) == 3 and not set(train).intersection(val),
        "Invalid validation split",
    )


def check_reference(x, reference):
    diff = float(np.max(np.abs(x - np.asarray(reference).reshape(x.shape))))
    require(diff < 1.0e-6, f"Historical LAR changed by {diff}")


def run(a):
    import torch
    from safetensors.torch import load_file
    from diffusers import QwenImage21Pipeline

    p = read(a.work / "plan.json")
    checks = read(a.work / "support/check.json")
    pipe = pipeline(
        QwenImage21Pipeline, str(a.model), resolve_vae(a.model), torch.bfloat16, text_encoder=None
    )
    pipe.vae.to(device="cuda", dtype=torch.bfloat16).eval()
    net = pipe.transformer.requires_grad_(False).to(device="cuda", dtype=torch.bfloat16).eval()
    tasks = []
    with torch.inference_mode():
        for idx in a.indices:
            case = p["cases"][idx]
            g = case["group"]
            require(
                all(
                    read(root / "training" / g / "complete.json")["group"] == g
                    for root in (a.work, a.work / "branch")
                ),
                "Expected completed training before validation",
            )
            inputs = load_support(a.work, idx, case)
            hold = a.work / "after" / f"{idx}.npy"
            m = read(hold.with_suffix(".json"))
            require(m["group"] == g and m["sha"] == digest(hold), "Changed validation source")
            check_split(checks[str(idx)]["sources"], m["ids"])
            raw = np.load(hold, allow_pickle=False)
            require(raw.shape == (3, 256, 256) and raw.dtype == np.bool_, "Wrong masks")
            targets = [fixed_input(pipe, mask, i) for mask, i in zip(raw, m["ids"])]
            trace = Changes()
            observe(net, inputs, trace, 0)
            tasks.append((idx, g, inputs, trace, targets))
        activate(pipe, a.work / "anchors" / str(a.indices[0]) / "600" / WEIGHTS)
        for idx, g, inputs, trace, targets in tasks:
            results = []

            def post(kind, step, sha):
                with evaluating(net):
                    loss = torch.stack([velocity_error(net, inputs[0], b).mean(1) for b in targets])
                require(
                    tuple(loss.shape) == (3, 4) and torch.isfinite(loss).all().item(),
                    "Bad validation shape",
                )
                results.append(
                    dict(kind=kind, step=step, weight=sha, loss=loss.tolist(), mse=loss.mean().item())
                )

            branch = []
            for key in [*range(600, 701, 10), "old700"]:
                if key in (600, "old700"):
                    s = 600 if key == 600 else 700
                    f = a.work / "anchors" / str(idx) / str(s) / WEIGHTS
                    sha = digest(f)
                    require(sha == p["cases"][idx]["sha"][str(s)], "Original endpoint changed")
                else:
                    s = key
                    f, r = stage(a.work / "branch", g, s)
                    sha = r["sha"]
                with install(net, f) as items:
                    metrics = observe(net, inputs, trace, s)
                layers = alignment(items, len(inputs[1]))
                mat = np.array([item["lar"] for item in layers]).reshape(32, 4, 4)
                if key in (600, "old700"):
                    check_reference(mat, read(a.work / "checks/calibration.json")[g][str(s)])
                    print("calibrated", g, s, flush=True)
                if key != "old700":
                    branch.append(
                        dict(weight=sha, layers=layers, bands=collapse(mat, p["block_bands"]), **metrics)
                    )
                post("archive" if key in (600, "old700") else "branch", s, sha)
            for step in STEPS:
                f, r = stage(a.work, g, step)
                copy_adapter(net, load_file(str(f)))
                post("replay", step, r["sha"])
            dest = a.work / "heldout" / f"{idx}.json"
            atomic_json(
                dest,
                dict(group=g, diagnostics=branch, results=results, device=torch.cuda.get_device_name()),
            )
            print(g, len(results), len(branch), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--indices", type=int, nargs="+", required=True)
    run(p.parse_args())
