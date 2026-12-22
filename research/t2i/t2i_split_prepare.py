"""Bind the frozen validation/probe inputs to the corresponding two checkpoints per defect."""

import argparse
from pathlib import Path

from crisp_qwen.core.io import atomic_json, atomic_text, read, require, staged_dir
from crisp_qwen.core.hashing import digest
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_split_render import ARMS


def assign(index, workers):
    require(1 <= workers <= 28, "One to 28 logical slots")
    return index % workers, (index + max(1, workers * 2 // 5)) % workers


def prepare(phase, loss, sweep, transfer, root, workers):
    from safetensors.torch import save_file, load_file

    tasks = [s for s in read(phase / "inputs/tasks.json") if s["kind"] != "dense"]
    require(
        len(tasks) == len(set(x["group"] for x in tasks)) == 28, "Wrong set of original training runs"
    )
    sources = {"sweep": sweep, "transfer": transfer}
    records = []
    with staged_dir(root / "inputs") as dest:
        for i, task in enumerate(tasks):
            g = task["group"]
            name = task["path"]
            ref = read(loss / "repeat" / Path(name).with_suffix(".json"))
            require(
                ref["group"] == g and ref["panel"] == task["panel"] and ref["ids"] == task["ids"][:3],
                "Reference mismatch",
            )
            src = phase / "inputs" / name
            require(digest(src) == task["sha"], "Frozen input drift")
            save_file({"prompt": load_file(str(src))["prompt"].contiguous()}, str(dest / name))
            weights = {}
            for step in sorted({s for spans in ARMS.values() for s in spans}):
                path = sources[task["kind"]] / "weights" / str(step) / g / WEIGHTS
                sha = digest(path)
                require(
                    sha
                    == task["weights"][str(step)]
                    == next(s["weight"] for s in ref["results"] if s["step"] == step),
                    "Adapter mismatch",
                )
                weights[str(step)] = sha
            main, check = assign(i, workers)
            records.append(
                dict(
                    index=i,
                    group=g,
                    kind=task["kind"],
                    panel=task["panel"],
                    weights=weights,
                    file=name,
                    sha=digest(dest / name),
                    main=main,
                    check=check,
                )
            )
        atomic_json(dest / "plan.json", records)
    script = Path(__file__).with_name("t2i_split_render.py")
    (root / "checks").mkdir(exist_ok=True)
    atomic_text(root / "checks/code.sha", digest(script) + "  research/t2i/t2i_split_render.py\n")
    (root / "report").mkdir(exist_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("phase", "loss", "sweep", "transfer", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=10)
    prepare(**vars(p.parse_args()))
