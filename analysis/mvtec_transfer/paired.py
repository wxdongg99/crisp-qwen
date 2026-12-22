"""Compatibility entry for the original five-seed Grid/Leather study."""

import argparse
from pathlib import Path
import torch
from crisp_qwen.core.io import locked
from compare import BUDGET, CATEGORIES, METHODS, SEEDS
from crisp_qwen.evaluation.native.engine import train as fit, native_module as native_module


def train(t, c, name, seed):
    fit(
        t,
        c,
        name,
        seed,
        root=Path("results") / c / name / t / str(seed),
        src=Path("packed") / c / name,
        repo=Path("crisp"),
        epochs=BUDGET[t][0],
        samples=500,
        legacy=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=BUDGET)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    task, category, method, seed = args.task, args.category, args.method, args.seed
    with locked(Path("logs") / f"{task}-{category}-{method}-{seed}.lock"):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            train(task, category, method, seed)
