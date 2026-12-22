"""Time real crisp-v2 view preparation; check every timed output against the saved bank."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require
from crisp_qwen.generation.qwen.views import CRISP_V2, examples, validate_manifest


def benchmark(inputs, data):
    meta = read(inputs / "views.json")
    require(meta.get("augmentation") == CRISP_V2, "Need a crisp-v2 bank")
    validate_manifest(meta)
    require(
        meta["arrays_sha256"] == digest(inputs / "views.npz")
        and meta["source_sha256"] == digest(data / "manifest.json"),
        "Changed pixels or data manifest",
    )
    with np.load(inputs / "views.npz") as f:
        images, masks = f["target"], f["mask"]

    def run(device):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        out = list(
            examples(
                data,
                meta["views"],
                meta["seed"],
                meta["steps_per_pattern"],
                meta["augment_probability"],
                CRISP_V2,
                device=device,
            )
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        require(len(out) == len(images) == len(meta["rows"]), "View count mismatch")
        for j, (x, m, row) in enumerate(out):
            require(
                np.array_equal(images[j], x) and np.array_equal(masks[j], m), f"Pixel mismatch at {j}"
            )
            require(all(meta["rows"][j].get(k) == v for k, v in row.items()), f"Metadata mismatch at {j}")
        print(
            f"{device} {len(out)} rows exact, {elapsed:.3f} s, {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB",
            flush=True,
        )
        return elapsed

    cpu = run("cpu")
    first = run("cuda")
    warm = run("cuda")
    print(f"Geometry only, speedup {cpu / first:.2f}x first, {cpu / warm:.2f}x warm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.inputs, args.data)
