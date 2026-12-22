"""Offline viewer for the verified, fixed-epoch classification and localization panel."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.evaluation.zju.summary import collect
from crisp_qwen.evaluation.zju.panels import final_outputs, test_groups
from crisp_qwen.core.io import atomic_text, data_url, read, require
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT
from crisp_qwen.data.zju.protocol import SMALL_AREA


COLORS = ["#081629", "#1f586c", "#1bb796", "#f2c955", "#ff533c"]


def raster(scores, colors):
    """Index a fixed palette using the full [0, 1] interval, never per-image extrema."""
    require(np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1, "Invalid pixel scores")
    values = np.rint(255 * scores).astype(np.uint8)
    image = Image.fromarray(values)
    anchors = np.array([list(bytes.fromhex(c[1:])) for c in colors])
    grid = np.linspace(0, 255, len(colors))
    palette = np.stack([np.interp(np.arange(256), grid, channel) for channel in anchors.T], axis=1)
    image.putpalette(palette.round().astype(np.uint8).tobytes())
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def real_cases(pilot):
    from crisp_qwen.evaluation.zju.localization import check_test, test_data

    images, gt, labels = test_data(pilot)
    hashes = [hash_bytes(x) for x in images]
    check_test(hashes, gt)
    keys = [r["key"] for r in read(pilot / "data/manifest.json") if r["split"] == "holdout"]
    keys.extend(r["base_id"] for r in read(pilot / "probe/test_normal.json"))
    require(len(set(keys)) == len(keys) == 2 * HOLDOUT, "Missing or duplicate case")
    cases = []
    for i, key in enumerate(keys):
        file = (
            pilot / "data/pairs" / key / "target.png"
            if i < HOLDOUT
            else pilot / "probe/test_normal" / (key + ".png")
        )
        cases.append(
            dict(
                key=key,
                label=str(labels[i]),
                area=float(gt[i].mean()),
                image=data_url(file),
                mask=raster(gt[i], ["#081629", "#ffffff"]),
                runs=[],
            )
        )
    return cases, hashes, gt


def add_run(root, method, seed, cases, hashes, gt):
    cls = root / "eval" / method / "cls"
    rows = read(cls / "inputs/test_rows.json")
    folder = cls / f"runs/{method}/{seed}"
    _, _, predictions = final_outputs(folder, read(folder / "result.json"), rows)
    groups = test_groups(rows)
    lookup = {rows[i]["sha"]: i for i in groups["primary"] + groups["normal"]}
    require(len(lookup) == len(cases) and set(lookup) == set(hashes), "Different classification inputs")
    loc = root / "eval" / method / f"loc/localization/{method}/{seed}"
    result = read(loc / "result.json")
    path = loc / "scores.npy"
    require(
        result["test_sha"] == hashes
        and result["gt_sha"] == hash_bytes(gt)
        and result["prediction_sha"] == digest(path),
        "Different localization order or scores",
    )
    scores = np.load(path, allow_pickle=False, mmap_mode="r")
    require(scores.shape == gt.shape, "Different map shape")
    for i, case in enumerate(cases):
        j = lookup[hashes[i]]
        require(rows[j]["key"] == case["key"] and rows[j]["label"] == case["label"], "Wrong image key")
        case["runs"].append(dict(pred=CLASSES[predictions[j]], score=raster(scores[i], COLORS)))


def build(root, pilot, methods, out):
    require(len(methods) == len(set(methods)) >= 2, "Provide distinct generators")
    panel = collect(root, methods)
    seeds = sorted({r["seed"] for r in panel if r["method"] in methods})
    cases, hashes, gt = real_cases(pilot)
    for name in methods:
        for seed in seeds:
            add_run(root, name, seed, cases, hashes, gt)
            correct = sum(c["runs"][-1]["pred"] == c["label"] for c in cases[:HOLDOUT])
            expected = [r["correct"] for r in panel if r["method"] == name and r["seed"] == seed]
            require(expected == [correct], "Top-1 count disagrees with evaluation")
    payload = dict(methods=methods, seeds=seeds, cases=cases, threshold=SMALL_AREA, colors=COLORS)
    template = Path(__file__).with_suffix(".html").read_text()
    atomic_text(
        out,
        template.replace("__PANEL__", json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")),
    )
    print(f"Verified {len(cases)} real images and {len(cases) * len(methods) * len(seeds)} maps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "pilot", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--methods", required=True, nargs="+")
    build(**vars(p.parse_args()))
