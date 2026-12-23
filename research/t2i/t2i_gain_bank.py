"""Create training-only inputs and bind repeat indices to unique source bitmaps."""

import argparse
from pathlib import Path
from collections import Counter
import random

from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.generation.qwen.vae import pipeline, resolve_vae, default_model, FIX_SHA
from research.t2i.t2i_gradient_bank import originals
from research.t2i.t2i_validation import reference_latent

TIMES = (875, 625, 375, 125)
NOISE = (880000, 890000, 900000, 910000)
DENSE = ("grid/glue", "leather/cut", "capsule/poke", "pcb1/melt")
SEEDS = (23, 47)
BATCH = 4
END = 1000


def batches(count, seed, total=END):
    """Pinned single-bucket training sampler. Verify against the real loader on every step."""
    require(count % BATCH == 0, "Incomplete bucket")
    rng = random.Random(seed)
    sequence = []
    while len(sequence) < total:
        indices = list(range(count))
        rng.shuffle(indices)
        bucket = [indices[i : i + BATCH] for i in range(0, count, BATCH)]
        rng.shuffle(bucket)
        sequence.extend(bucket)
    return sequence[:total]


def windows(order, sources, n, every):
    """Use the latest valid update in each trailing ten-step window, never borrow from the future."""
    result = {}
    for end in range(every, len(order) + 1, every):
        for s in range(end, end - 10, -1):
            seen = {sources[i] for i in order[s - 1]}
            if 0 < len(seen) < n:
                result[s] = end
                break
    return result


def prepare(args):
    import torch
    from safetensors.torch import load_file, save_file
    from diffusers import QwenImage21Pipeline

    vae = resolve_vae(args.model)
    require(vae.identity["weights_sha"] == FIX_SHA, "Incorrect encoder")
    pipe = pipeline(
        QwenImage21Pipeline, args.model, vae, torch.bfloat16, transformer=None, text_encoder=None
    )
    pipe.vae.requires_grad_(False).cuda().eval()
    old = read(args.parents / "plan/tasks.json")
    refs = {r["group"]: r for r in read(args.parents / "conditions/jobs.json")["jobs"]}
    data = []
    with torch.inference_mode():
        for i, job in enumerate(old):
            g = job["group"]
            panel = args.sweep / "inputs/panel" if i < 10 else args.transfer / "panels" / g.split("/")[0]
            inputs = originals(panel, g, job["panel"])
            prompt = args.parents / f"conditions/{i}/text.pt"
            require(job["index"] == i and refs[g]["prompt"] == digest(prompt), "Unmatched text")
            z = torch.cat([reference_latent(pipe, m, j) for j, m in inputs])
            out = args.root / f"bank/{i}.safetensors"
            require(not out.exists(), "Refuse replacement")
            save_file(
                dict(prompt=load_file(str(prompt))["prompt"].contiguous(), latent=z.cpu().contiguous()),
                str(out),
            )
            data.append(
                dict(
                    index=i,
                    group=g,
                    panel=job["panel"],
                    files=job["files"],
                    ids=[j for j, _ in inputs],
                    pixels=[hash_bytes(m) for _, m in inputs],
                    sha=digest(out),
                    dense=g in DENSE,
                )
            )
            print(i, g, len(inputs), flush=True)
    require(len(data) == 28 and sum(len(x["ids"]) for x in data) == 164, "Changed sources")
    atomic_json(args.root / "bank/plan.json", data)


def loader_sources(job, dataset):
    table = job["pixels"]
    sources = [table.index(hash_bytes((x[0] > 0).numpy())) for x, b in dataset.pixel_values]
    require(
        len(dataset.buckets) == 1
        and len(sources) == len(job["files"]) - 1
        and set(sources) == set(range(len(table)))
        and len(set(Counter(sources).values())) == 1,
        "Training repeats differ from source mapping",
    )
    return sources


def training_bank(root, job):
    import torch
    from safetensors.torch import load_file

    f = root / f"bank/{job['index']}.safetensors"
    require(digest(f) == job["sha"], "Changed source bank")
    data = load_file(str(f), device="cuda")
    z = data["latent"]
    n = len(job["ids"])
    require(z.shape == (n, 64, 1, 16, 16), "Unexpected training latent")
    times = torch.tensor(TIMES, device="cuda") / 1000
    eps = torch.stack(
        [
            torch.randn(
                (4, *z.shape[1:]),
                device="cuda",
                dtype=z.dtype,
                generator=torch.Generator(device="cuda").manual_seed(seed + idx),
            )
            for seed in NOISE
            for idx in job["ids"]
        ]
    )
    clean = z.repeat(len(NOISE), 1, 1, 1, 1).unsqueeze(1)
    sigma = times.to(z.dtype).view(1, 4, 1, 1, 1, 1)
    noisy = ((1 - sigma) * clean + sigma * eps).flatten(0, 1)
    # Qwen Image 2.1 packs by flattening space without patches.
    x = noisy.flatten(2).transpose(1, 2).contiguous()
    y = (eps - clean).flatten(0, 1)
    return data["prompt"], x, y, times.repeat(n * len(NOISE))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sweep", "transfer", "parents", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--model", default=default_model())
    prepare(p.parse_args())
