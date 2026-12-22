"""Independently score the selected state with the actual, frozen new_crisp test function."""

import argparse
from pathlib import Path

import torch
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest

from compare import BUDGET, CATEGORIES, METHODS, SEEDS
from paired import native_module
from panel import args_for


@torch.no_grad()
def verify(path):
    r = read(path / "result.json")
    cfg = r["run"]
    c = cfg["category"]
    m = cfg["method"]
    t = cfg["task"]
    s = cfg["seed"]
    require(path == Path("results") / c / m / t / str(s), "identity mismatch")
    require(
        r["model_sha"] == digest(path / "best.pt") and r["output_sha"] == digest(path / "selected.npy"),
        "damaged output",
    )
    require(r["winner"] == max(r["history"], key=lambda v: v["selection"]), "selection changed")
    target = r["winner"]["metrics"]
    epochs = 30 if t == "cls" else 200
    require([v["epoch"] for v in r["history"]] == list(range(1, epochs + 1)), "epoch count")
    require(
        cfg["program"]
        == digest(Path("crisp") / ("train-classification.py" if t == "cls" else "train-localization.py")),
        "changed reference",
    )
    native = native_module(t)
    args = args_for(c, m)
    net = (
        native.resnet34(weights=None, num_classes=len(cfg["classes"]))
        if t == "cls"
        else native.DiscriminativeSubNetwork(in_channels=3, out_channels=2)
    )
    net.load_state_dict(torch.load(path / "best.pt", map_location="cpu", weights_only=True))
    net = net.cuda().eval()
    if t == "cls":
        score = float(native.test(args, c, net, cfg["classes"]))
        record = {"accuracy": score}
    else:
        row = native.test(args, c, net)
        record = dict(zip(["auroc_i", "auroc_p", "ap_p", "pro"], row))
    difference = {key: float(value - target[key]) for key, value in record.items()}
    print("replay", path, difference, flush=True)
    require(max(map(abs, difference.values())) < 1e-6, "native replay mismatch")
    return dict(
        record=record,
        delta=difference,
        result_sha=digest(path / "result.json"),
        model_sha=r["model_sha"],
        epoch=r["winner"]["epoch"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run IDs, for example cls-grid-baseline-0")
    args = parser.parse_args()
    Path("checks").mkdir(exist_ok=True)
    for task in args.runs:
        kind, c, method, seed = task.split("-")
        require(
            kind in BUDGET and c in CATEGORIES and method in METHODS and seed in set(map(str, SEEDS)),
            "Invalid run",
        )
        folder = Path("results") / c / method / kind / seed
        dest = Path("checks") / ("replay-" + task + ".json")
        if dest.exists():
            require(read(dest)["result_sha"] == digest(folder / "result.json"), "Stale replay record")
        else:
            atomic_json(dest, verify(folder))
