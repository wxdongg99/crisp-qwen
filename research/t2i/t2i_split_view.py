"""Publish an offline four-way mask gallery. Images stay in the experiment directory."""

import argparse
from pathlib import Path
import io
import base64
import json
import numpy as np
from PIL import Image
from scipy.stats import rankdata

from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_view import numeric
from research.t2i.t2i_split_render import SEEDS
from research.t2i.t2i_split_score import names, unpack
from research.t2i.t2i_split_metrics import PAIRS

ORDER = (4, 0, 2, 5, 3, 1)


def tile(masks):
    buf = io.BytesIO()
    strip = np.concatenate([masks[i] for i in ORDER], axis=1)
    Image.fromarray(strip).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def central(examples, pairs=PAIRS):
    """Choose an actual seed near the median absolute change in the selected counterfactual pairs."""
    good = [j for j, x in enumerate(examples) if x]
    require(good, "No jointly valid examples")
    x = np.array(
        [
            [
                examples[i][name][k]
                for name in pairs
                for k in ("centroid", "area_change", "aligned_change", "high16")
            ]
            for i in good
        ]
    )
    score = np.abs(rankdata(x, axis=0) - (len(good) + 1) / 2).mean(1)
    return good[score.argmin()]


def series(work, job, mode, audit):
    seed, n = SEEDS[mode]
    images = []
    effects = []
    for key in names(job, mode, n):
        folder = work / "results" / key
        f = work / "scores" / (key + ".json")
        require(
            audit[key]["scores"] == digest(f)
            and audit[key]["run"] == digest(folder / "run.json")
            and read(folder / "run.json")["sha"] == digest(folder / "masks.npz"),
            "Changed image evidence",
        )
        images.extend(tile(x) for x in unpack(folder).transpose(1, 0, 2, 3))
        effects.extend(r["effects"] for r in read(f)["rows"] if r["arm"] == "A")
    require(len(images) == len(effects) == n, "Bad seed count")
    return dict(seed=seed, default=int(central(effects)), images=images)


def run(work, out, page):
    audit = read(out / "audit.json")
    data = {
        k: [numeric(r) for r in csv_rows(out / (k + ".csv"))]
        for k in (
            "arms",
            "stages",
            "changes",
            "intervention",
            "validation-means",
            "validation",
            "candidate",
        )
    }
    data["times"] = audit["times"]
    data["areas"] = read(out / "area.json")
    tasks = read(work / "inputs/plan.json")
    data["gallery"] = {
        mode: {g["group"]: series(work, g, mode, audit["batches"]) for g in tasks} for mode in SEEDS
    }
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    atomic_text(page, Path(__file__).with_suffix(".html").read_text().replace("__SPLIT__", body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "out", "page"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
