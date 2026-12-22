"""Re-evaluate frozen mixed-bank runs on every non-training defect, preserving the independent controls."""

import argparse
from pathlib import Path

import numpy as np
import torch

from crisp_qwen.evaluation.zju.summary import collect, report, result_row
from crisp_qwen.evaluation.zju.panels import final_results, test_groups
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.tensors import deterministic
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.metrics import pixel_ap
from crisp_qwen.evaluation.zju.localization import area_ap, check_test, evaluate, test_data
from crisp_qwen.data.zju.cohort_ids import HOLDOUT, VALIDATION
from crisp_qwen.data.spec import REAL_IDS
from crisp_qwen.data.zju.protocol import SMALL_AREA
from crisp_qwen.data.zju.sets import GeneratedSet


def classification(folder, method, seed, target_hashes):
    rows = read(folder / "inputs/test_rows.json")
    ids = test_groups(rows)["legacy"]
    expected = {k for k, s in REAL_IDS.items() if s != "train"}
    require(
        {rows[i]["key"] for i in ids} == expected and len(ids) == len(expected),
        "Invalid non-training IDs",
    )
    require({rows[i]["sha"] for i in ids} == target_hashes, "Defects differ between tasks")
    run = folder / "runs" / method / str(seed)
    rec = read(run / "result.json")
    metrics, comparison = final_results(run, rec, rows)
    return metrics["legacy"], comparison


def check_training_set(dataset, hashes, gt):
    masks = {hash_bytes(mask) for mask in gt if mask.any()}
    for row in dataset.rows:
        require(
            row["mask_sha"] not in masks
            and row["base_sha"] not in hashes
            and all(render["rgb_sha"] not in hashes for render in row["renders"].values()),
            f"Training overlap at {row['key']}",
        )


def localization(folder, out, images, gt, classes, hashes):
    from unet_utils.model_unet import DiscriminativeSubNetwork

    rec = read(folder / "result.json")
    require(
        digest(folder / "final.pt") == rec["checkpoint_sha"]
        and digest(folder / "scores.npy") == rec["prediction_sha"],
        folder,
    )
    keep = list(range(HOLDOUT)) + list(range(len(gt) - HOLDOUT, len(gt)))
    require(
        [hashes[i] for i in keep] == rec["test_sha"] and hash_bytes(gt[keep]) == rec["gt_sha"],
        "Original test order changed",
    )
    model = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64)
    model.load_state_dict(
        torch.load(folder / "final.pt", map_location="cpu", weights_only=True), strict=True
    )
    out.mkdir(parents=True)
    scores_info = evaluate(model.cuda(), images, gt, classes, out)
    scores = np.load(out / "scores.npy", allow_pickle=False)
    error = float(np.max(np.abs(scores[keep] - np.load(folder / "scores.npy", allow_pickle=False))))
    require(error < 1e-5, "Overlapping predictions changed")
    require(
        abs(pixel_ap(gt, scores) - scores_info["ap_p"]) < 1e-10, "Independent AP calculation disagrees"
    )
    scores_info.update(area_ap(gt, scores))
    atomic_json(
        out / "result.json",
        dict(
            checkpoint_sha=rec["checkpoint_sha"],
            max_strict_delta=error,
            scores_sha=digest(out / "scores.npy"),
            metrics=scores_info,
        ),
    )
    print(folder.parent.name, folder.name, "AP", scores_info["ap_p"], "strict delta", error, flush=True)
    return scores_info


def validate(root, pilot, dest, methods):
    deterministic()
    original = collect(root, methods)
    images, gt, labels = test_data(pilot, include_validation=True)
    hashes = [hash_bytes(x) for x in images]
    check_test(hashes, gt, include_validation=True)
    positives = HOLDOUT + VALIDATION
    for method in methods:
        check_training_set(GeneratedSet(root / "sets" / method), set(hashes), gt)
    with staged_dir(dest) as stage:
        results = []
        controls = [
            name for name in methods if "base" in read(root / f"eval/{name}/cls/protocol.json")["methods"]
        ]
        for row in original:
            method, seed = row["method"], row["seed"]
            run = root / "eval" / (controls[0] if method == "base" else method)
            cls, comparison = classification(run / "cls", method, seed, set(hashes[:positives]))
            loc = None
            if method != "base":
                loc = localization(
                    run / f"loc/localization/{method}/{seed}",
                    stage / method / str(seed),
                    images,
                    gt,
                    labels,
                    hashes,
                )
            entry = result_row(method, seed, cls, loc)
            entry.update(comparison)
            results.append(entry)
        report(stage, results, localization_positives=positives)
        atomic_json(
            stage / "verified.json",
            dict(
                positive_images=positives,
                negative_images=HOLDOUT,
                positive_pixels=int(gt.sum()),
                pixels=gt.size,
                gt_sha=hash_bytes(gt),
                image_hashes=hashes,
                large=int((gt.mean((1, 2)) > SMALL_AREA).sum()),
                training_intersections=0,
                classification_runs=len(results),
                localization_runs=sum("ap_p" in r for r in results),
                splits=["val", "holdout"],
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "dest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["ldm", "lora", "patterns"])
    validate(**vars(parser.parse_args()))
