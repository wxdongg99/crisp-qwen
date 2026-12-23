"""Create fixed flow targets from distinct training sources only. Do not load any holdout masks."""

from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from crisp_qwen.core.io import require, read, atomic_json
from crisp_qwen.core.hashing import digest, hash_bytes
from research.t2i.t2i_validation import fixed_input
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae, default_model, FIX_SHA


def originals(panel, group, expected):
    meta = read(panel / "manifest.json")
    require(
        digest(panel / "manifest.json") == expected
        and digest(panel / "repeat.json") == meta["targets"]["repeat"],
        "Changed input manifest",
    )
    ids = meta["groups"][group]["support"]
    selected = {}
    for q in read(panel / "repeat.json")["rows"]:
        i = q["source"]
        if i not in ids or i in selected:
            continue
        m = meta["rows"][i]
        require(
            m["group"] == group == q["group"] and m["role"] == "support" and m["pixels"] == q["pixels"],
            "Not original support",
        )
        f = panel / "repeat" / q["file"]
        with Image.open(f) as image:
            pixels = np.asarray(image.convert("L")) > 0
        require(
            pixels.shape == (256, 256) and digest(f) == q["sha"] and hash_bytes(pixels) == q["pixels"],
            "Unverified training mask",
        )
        selected[i] = pixels
    require(
        set(selected) == set(ids) and len({hash_bytes(x) for x in selected.values()}) == len(ids) >= 3,
        "Invalid or duplicate sources",
    )
    return [(i, selected[i]) for i in ids]


def run(args):
    import torch
    from safetensors.torch import load_file, save_file
    from diffusers import QwenImage21Pipeline

    vae = resolve_vae(args.model)
    require(vae.identity["weights_sha"] == FIX_SHA, "Wrong VAE")
    pipe = pipeline(
        QwenImage21Pipeline, args.model, vae, torch.bfloat16, transformer=None, text_encoder=None
    )
    pipe.vae.requires_grad_(False).cuda().eval()
    tasks = read(args.phase / "inputs/tasks.json")
    jobs = {x["group"]: x for x in read(args.parents / "conditions/jobs.json")["jobs"]}
    root = args.root
    dest = root / "bank"
    dest.mkdir(exist_ok=True)
    rows = []
    with torch.inference_mode():
        for index, q in enumerate(tasks):
            g = q["group"]
            d = q["kind"] == "dense"
            ref = jobs[g]
            panel = (
                args.sweep / "inputs/panel"
                if ref["index"] < 10
                else args.transfer / "panels" / g.split("/")[0]
            )
            src = originals(panel, g, q["panel"])
            prompt = args.parents / f"conditions/{ref['index']}/text.pt"
            require(
                digest(prompt) == ref["prompt"] and (d or ref["weight"] == q["weights"]["300"]),
                "Changed prompt",
            )
            out = dest / f"{ref['index']}.safetensors"
            if not out.exists():
                data = [fixed_input(pipe, mask, i, noise_seed=780000) for i, mask in src]
                save_file(
                    dict(
                        prompt=load_file(str(prompt))["prompt"].contiguous(),
                        tokens=torch.stack([x[0] for x in data]).cpu(),
                        target=torch.stack([x[1] for x in data]).cpu(),
                        times=data[0][2].cpu(),
                    ),
                    str(out),
                )
            weights = {int(s): v for s, v in q["weights"].items() if int(s) > 0}
            require(
                sorted(weights) == list(range(10 if d else 100, 1001, 10 if d else 100)), "Missing stage"
            )
            rows.append(
                dict(
                    index=index,
                    group=g,
                    dense=d,
                    bank=out.name,
                    sha=digest(out),
                    prompt=ref["prompt"],
                    ids=[i for i, _ in src],
                    weights=weights,
                )
            )
            print(index, g, len(src), flush=True)
    require(len(rows) == 32 and len(jobs) == 28, "Wrong cohort")
    atomic_json(dest / "tasks.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sweep", "transfer", "phase", "parents", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--model", default=default_model())
    run(p.parse_args())
