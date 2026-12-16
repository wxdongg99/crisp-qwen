"""Verify the fixed ZJU pilot artifacts and independently recompute pooled pixel AP."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from PIL import Image

from zju_common import digest as sha
from zju_common import hash_bytes as pixel_hash
from zju_common import pixel_ap, read, require
from zju_loc_data import PRIMARY, PROTOCOLS, test_data, training_data
from zju_pairs import CLASSES, fingerprint, mark
from zju_protocol import (
    GUIDE_SLOTS,
    HOLDOUT,
    PILOT_RENDER_STEPS,
    REAL_IDS,
    RENDER_SEEDS,
    TRAIN,
    detector_plan,
)

METRICS = ("ap_p", "auroc_p", "f1_p", "pro", "auroc_i", *CLASSES)
GROUPS = {"ldm_control": ("ldm", "recon"), "qwen_control": ("qwen", "lora"), "ti_control": ("tokens",)}


def verify_inputs(root):
    data, probe = root / "data", root / "probe"
    rows = read(data / "manifest.json")
    s = read(probe / "manifest.json")
    normals = read(probe / "test_normal.json")
    expected = REAL_IDS
    require(
        len(rows) == len(expected) and {r["key"]: r["split"] for r in rows} == expected,
        "Real split mismatch",
    )
    require(
        len(s) == TRAIN and {r["key"] for r in s} == {k for k, v in expected.items() if v == "train"},
        "Unexpected support IDs",
    )
    bases = [r for r in rows if "base_id" in r] + s + normals
    require(
        len(bases) == len({r["base_id"] for r in bases}) == len(REAL_IDS) + HOLDOUT,
        "Duplicate or missing normal IDs",
    )
    require(
        len({r["rgb_sha256"] for r in rows} | {r["base_sha256"] for r in bases})
        == len(REAL_IDS) + len(bases),
        "Duplicate image pixels across cohorts",
    )
    for manifest, base in [(rows, data), (s, probe)]:
        for r in manifest:
            d = base / "pairs" / r["key"]
            m = np.asarray(Image.open(d / "mask.png"))
            require(
                set(np.unique(m)) == {0, 255} and pixel_hash(m > 0) == r["mask_sha256"],
                "Nonbinary or changed mask",
            )
            if base == data:
                tgt = Image.open(d / "target.png")
                require(fingerprint(tgt) == r["rgb_sha256"], "Target digest mismatch")
                require(
                    fingerprint(mark(tgt, m > 0)) == fingerprint(Image.open(d / "guide.png")),
                    "Guide changed",
                )
            if "base_id" in r:
                x = Image.open(d / "base.png")
                require(fingerprint(x) == r["base_sha256"], "Background digest mismatch")
                require(
                    fingerprint(mark(x, m > 0)) == fingerprint(Image.open(d / "base_guide.png")),
                    "Background guide changed",
                )
    train = read(root / "adapter/launch.json")
    require(train["pairs_sha256"] == sha(data / "train/train.parquet"), "Training pairs changed")
    require(
        read(root / "adapter/train_receipt.json")["adapter_sha256"]
        == sha(root / "adapter/pytorch_lora_weights.safetensors"),
        "LoRA export changed",
    )
    require(
        read(root / "ti/train_receipt.json")["sha256"] == sha(root / "ti/tokens.safetensors"),
        "Token export changed",
    )
    steps = [json.loads(line) for line in (root / "ti/steps.jsonl").read_text().splitlines()]
    require(
        Counter(t["key"] for t in steps) == Counter({r["key"]: 5 for r in s}),
        "Unexpected token training schedule",
    )
    total = 0
    for dest, src, manifest in ((root, data, rows), (probe, probe, s)):
        inputs = {r["key"]: r for r in manifest if r["split"] != "train"}
        for group, modes in GROUPS.items():
            remaining = {(mode, key, seed) for mode in modes for key in inputs for seed in RENDER_SEEDS}
            for line in (dest / group / "records.jsonl").read_text().splitlines():
                receipt = json.loads(line)
                mode = receipt.get("mode", receipt.get("kind"))
                key, seed = receipt["key"], receipt["seed"]
                remaining.remove((mode, key, seed))
                r = inputs[key]
                require(receipt["split"] == r["split"], "Wrong render split")
                if "condition_sha" in receipt:
                    guide = "guide.png" if r["split"] == "val" else "base_guide.png"
                    x = Image.open(src / "pairs" / key / guide).convert("RGBA")
                    require(
                        hashlib.sha256(x.tobytes()).hexdigest() == receipt["condition_sha"],
                        "Condition digest mismatch",
                    )
                    require(
                        receipt["prompt"] == r["caption"]
                        and receipt["steps"] == PILOT_RENDER_STEPS
                        and receipt["slots"] == GUIDE_SLOTS,
                        "Wrong sampler receipt",
                    )
                else:
                    require(receipt["checkpoint"] == 20000, "Unexpected LDM checkpoint")
                require(
                    sha(dest / group / mode / str(seed) / (key + ".png")) == receipt["sha256"],
                    "Output image digest mismatch",
                )
                total += 1
            require(not remaining, "Unmatched render records")
    return total


def verify(root):
    total = verify_inputs(root)
    print("Verified images", total, flush=True)
    probe = root / "probe"
    images, gt, _ = test_data(root)
    test = sorted(pixel_hash(x) for x in images)
    require(len(test) == len(set(test)) == 2 * HOLDOUT, "Incorrect test count or duplicate test images")
    plan = detector_plan(read(probe / "protocol.json"), TRAIN * len(RENDER_SEEDS))
    require(
        plan["training_positive_sources"] == list(PRIMARY) and plan["seeds"],
        "Unrecognized training sources or missing seeds",
    )
    records = []
    common = {}
    summary = {}
    for mode in plan["training_positive_sources"] + list(PROTOCOLS):
        expected_records = training_data(root, mode)[3]
        require(len(expected_records) == plan["positives"], "Incorrect positive count")
        require(
            not any(r[k] in test for r in expected_records for k in ["base_sha", "image_sha"]),
            "Training overlaps test pixels",
        )
        for seed in plan["seeds"]:
            d = probe / "results" / mode / str(seed)
            run = read(d / "result.json")
            require(
                (run["mode"], run["seed"], run["steps"]) == (mode, seed, plan["steps"]),
                "Unexpected run identity",
            )
            require(
                len(run["loss"]) == plan["steps"] and np.isfinite(run["loss"]).all(),
                "Incomplete or nonfinite detector losses",
            )
            require(run["protocol_sha"] == sha(probe / "protocol.json"), "Detector protocol changed")
            if mode in PROTOCOLS:
                kind = PROTOCOLS[mode] + "_protocol"
                require(run[kind + "_sha"] == sha(probe / (kind + ".json")), "Changed detector manifest")
            require(
                run["records"] == expected_records and run["test_sha"] == test,
                "Changed records or test order",
            )
            shared = (run["init"], run["schedule_sha"])
            require(common.setdefault(seed, shared) == shared, "Unpaired initial state or test cohort")
            require(
                sha(d / "final.pt") == run["checkpoint_sha"]
                and sha(d / "scores.npy") == run["prediction_sha"],
                "Changed checkpoint or scores",
            )
            scores = np.load(d / "scores.npy", allow_pickle=False)
            require(scores.shape == gt.shape and np.isfinite(scores).all(), "Invalid detector score map")
            ap = pixel_ap(gt, scores)
            metrics = run["metrics"]
            require(abs(metrics["ap_p"] - ap) < 1e-10, "Recomputed pixel AP differs")
            row = dict(mode=mode, seed=seed, recomputed_ap=ap, **metrics.pop("class_ap"), **metrics)
            records.append(row)
        summary[mode] = {}
        for metric in METRICS:
            values = [r[metric] for r in records if r["mode"] == mode]
            summary[mode][metric] = {"mean": mean(values), "sd": stdev(values)}
        print(mode, summary[mode]["ap_p"], flush=True)
    with (root / "localization.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (root / "localization.json").write_text(json.dumps(summary, indent=2) + "\n")
    audit = dict(
        checked_png=total,
        detectors=len(records),
        test_images=len(test),
        test_positive_pixels=int(gt.sum()),
        test_pixels=gt.size,
        max_ap_difference=max(abs(r["ap_p"] - r["recomputed_ap"]) for r in records),
    )
    (root / "verified.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
