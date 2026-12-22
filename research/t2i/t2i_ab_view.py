"""Build a static local comparison page with no external requests."""

from pathlib import Path
import csv
import json
import argparse

import numpy as np
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest


def page(root):
    plan = read(root / "protocol.json")
    meta = read(root / "checks/probes.json")
    p = root / "report/scores"

    def tab(file):
        with open(p / (file + ".csv")) as f:
            data = list(csv.DictReader(f))
        return [
            {
                k: v if k in ("group", "arm", "category", "rule", "defect") else float(v)
                for k, v in row.items()
            }
            for row in data
        ]

    data = {k: tab(k) for k in ("summary", "masks", "defects", "paired")}
    data["weights"] = {k: [v["weights"][a]["step"] for a in "AB"] for k, v in plan["groups"].items()}
    data["labels"] = {c: v["labels"] for c, v in meta.items()}
    data["slots"] = {}
    data["lines"] = []
    for c, panel in meta.items():
        truth = np.load(root / "packed" / c / "A" / "truth_cls.npy", allow_pickle=False)
        for arm in ("A", "B"):
            for seed in plan["classification"]["seeds"]:
                result = read(root / "results" / c / arm / str(seed) / "result.json")
                rows = result["history"]
                correct = np.array([row["metrics"]["predicted"] for row in rows]) == truth
                require(
                    len(rows) == plan["classification"]["epochs"] and correct.shape[1] == len(truth),
                    "Curve mismatch",
                )
                data["lines"].append(
                    dict(
                        category=c,
                        arm=arm,
                        seed=seed,
                        full=(100 * correct.mean(1)).tolist(),
                        subset=(100 * correct[:, panel["include"]].mean(1)).tolist(),
                        loss=[row["train_loss"] for row in rows],
                    )
                )

    for k in data["weights"]:
        a, b = (read(root / "conditions" / k / side / "manifest.json") for side in "AB")
        slots = []
        for i, (x, y) in enumerate(zip(a, b)):
            require(
                all(x[q] == y[q] for q in ("mask_seed", "seed", "base", "number", "key", "base_sha")),
                "slot",
            )
            for arm, r in (("A", x), ("B", y)):
                for f in ["mask", "png", "ori"]:
                    require((root / "images" / arm / k / f / f"{i:04d}.png").is_file(), "image")
                require(
                    (root / "conditions" / k / arm / "pairs" / r["key"] / "guide.png").is_file(), "guide"
                )
            slots.append(
                [
                    x["base"],
                    x["mask_seed"],
                    x["seed"],
                    x["area"],
                    y["area"],
                    int(x["mask_sha"] == y["mask_sha"]),
                ]
            )
        require(len(slots) == 500, "missing")
        data["slots"][k] = slots
    s = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace(
            "__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        )
    )
    atomic_text(root / "AB.html", s)
    print(digest(root / "AB.html"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    page(parser.parse_args().root)
