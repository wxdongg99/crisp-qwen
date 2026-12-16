"""Render only an adapted checkpoint and repeat the fixed 3-seed real localization probe.

Run in the CRISP environment with its checkout on PYTHONPATH. Only the render
subprocess uses the Qwen environment. Never write into the reference pilot.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image

from legacy.score_zju_edits import score
from legacy.zju_localization_probe import run
from zju_common import atomic_json
from zju_common import digest as sha
from zju_common import pixel_ap, read, require
from zju_lfp import FLOW
from zju_loc_data import test_data, training_data
from zju_protocol import (
    GUIDE_SLOTS,
    HOLDOUT,
    PILOT_RENDER_STEPS,
    RENDER_SEEDS,
    SIZE,
    TRAIN,
    VALIDATION,
    detector_plan,
)


def check_render(dest, data, weights, expected):
    launch = read(dest / "launch.json")
    require(
        launch["sha256"] == weights and launch["steps"] == PILOT_RENDER_STEPS and launch["only_lora"],
        "Wrong LoRA weights, steps or mode",
    )
    require(
        launch["manifest_sha256"] == sha(data / "manifest.json")
        and launch["seeds"] == list(RENDER_SEEDS),
        "Changed seed list or source manifest",
    )
    manifest = read(data / "manifest.json")
    rows = [r for split in ("val", "holdout", "support") for r in manifest if r["split"] == split]
    records = [json.loads(line) for line in (dest / "records.jsonl").read_text().splitlines()]
    seen = {(z["key"], z["seed"]): z for z in records}
    require(
        len(seen) == len(records) == len(rows) * len(RENDER_SEEDS) == expected,
        "Unexpected or duplicate control records",
    )
    for i, r in enumerate(rows):
        key = r["key"]
        guide = "guide.png" if r["split"] == "val" else "base_guide.png"
        pixels = Image.open(data / "pairs" / key / guide).convert("RGBA").tobytes()
        for seed in RENDER_SEEDS:
            z = seen[key, seed]
            require(
                z["prompt"] == r["caption"] and z["condition_sha"] == hashlib.sha256(pixels).hexdigest(),
                "Changed prompt or condition",
            )
            require(
                (z["actual_seed"], z["steps"], z["slots"], z["mode"])
                == (
                    seed * 1000 + i,
                    PILOT_RENDER_STEPS,
                    GUIDE_SLOTS,
                    "lora",
                ),
                "Changed seed, mode or image slots",
            )
            require(
                sha(dest / "lora" / str(seed) / (key + ".png")) == z["sha256"],
                "Changed LoRA control image",
            )


def generate(a, sub, folder, ckpt, weights):
    data = folder / sub
    dest = (folder if sub == "data" else folder / "probe") / "qwen_control"
    expected = (VALIDATION + HOLDOUT if sub == "data" else TRAIN) * len(RENDER_SEEDS)
    log = dest / "records.jsonl"
    if not log.is_file() or len(log.read_text().splitlines()) != expected:
        cmd = [
            a.qwen_python,
            Path(__file__).with_name("qwen_pilot.py"),
            "--data",
            data,
            "--adapter",
            ckpt,
            "--only-lora",
            "--vae",
            read(ckpt.parent / "config.json").get("vae", {}).get("kind", "original"),
            "--dest",
            dest,
            "--model",
            read(ckpt.parent / "config.json")["model"],
        ]
        if dest.exists():
            cmd.append("--resume")
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        subprocess.run([str(x) for x in cmd], env=env, check=True)
    check_render(dest, data, weights, expected)


def prepare(folder, pilot, identity):
    if folder.exists():
        if read(folder / "source.json") != identity:
            raise ValueError("Refusing to mix incompatible evaluations")
        return
    stage = folder.with_name(folder.name + ".preparing")
    stage.mkdir(parents=True)
    shutil.copytree(pilot / "data", stage / "data")
    probe = stage / "probe"
    probe.mkdir()
    for item in ("pairs", "test_normal"):
        shutil.copytree(pilot / "probe" / item, probe / item)
    for name in ("manifest.json", "test_normal.json", "protocol.json"):
        shutil.copyfile(pilot / "probe" / name, probe / name)
    atomic_json(stage / "source.json", identity)
    stage.rename(folder)


def verify_detector(folder, pilot, seed, gt):
    base = read(pilot / f"probe/results/lora/{seed}/result.json")
    here = folder / f"probe/results/lora/{seed}"
    result = read(here / "result.json")
    plan = detector_plan(read(folder / "probe/protocol.json"), TRAIN * len(RENDER_SEEDS))
    require(
        (result["seed"], result["steps"], result["mode"]) == (seed, plan["steps"], "lora"),
        "Detector run does not match the plan",
    )
    require(
        len(result["loss"]) == plan["steps"] and np.isfinite(result["loss"]).all(),
        "Incomplete or nonfinite loss history",
    )
    require(sha(here / "final.pt") == result["checkpoint_sha"], "Detector checkpoint changed")
    require(sha(here / "scores.npy") == result["prediction_sha"], "Detector scores changed")
    for key in ("init", "schedule_sha", "test_sha", "protocol_sha"):
        require(result[key] == base[key], "Detector baseline settings differ")
    require(sha(folder / "probe/protocol.json") == result["protocol_sha"], "Detector protocol changed")
    require(result["records"] == training_data(folder, "lora")[3], "Different training records")
    require(
        len(result["records"]) == len(base["records"]) == plan["positives"], "Unexpected positive count"
    )
    for a, b in zip(result["records"], base["records"]):
        for k in ("base_sha", "label_sha", "key", "render_seed"):
            require(a[k] == b[k], "Inconsistent matched records")
    scores = np.load(here / "scores.npy", allow_pickle=False)
    require(gt.shape == scores.shape == (2 * HOLDOUT, SIZE, SIZE), "Incorrect score shape")
    metrics = result["metrics"]
    ap = pixel_ap(gt, scores)
    require(abs(ap - metrics["ap_p"]) < 1e-10, "Recomputed AP does not match")
    areas = gt.mean((1, 2))
    ids = areas <= 0.2
    require((areas > 0).sum() == HOLDOUT and ids.sum() > HOLDOUT, "Incorrect evaluation area split")
    large = (~ids) | (areas == 0)
    out = {k: v for k, v in metrics.items() if k != "class_ap"}
    out.update(metrics["class_ap"])
    return dict(
        seed=seed,
        recomputed_ap=ap,
        le20=pixel_ap(gt[ids], scores[ids]),
        gt20=pixel_ap(gt[large], scores[large]),
        **out,
    )


def evaluate(a):
    ckpt = a.root / a.arm / f"step-{a.step:05}"
    info = read(ckpt / "validation.json")
    require(info["step"] == a.step, "Wrong checkpoint step")
    require(info["adapter_sha"] == sha(ckpt / "pytorch_lora_weights.safetensors"), "LoRA digest mismatch")
    require(info["state_sha"] == sha(ckpt / "state.pt"), "Resume state digest mismatch")
    require(read(ckpt.parent / "config.json")["objective"] == a.arm, "Wrong objective")
    require(
        read(a.root / "inputs/views.json")["source_sha256"] == sha(a.pilot / "data/manifest.json"),
        "Views belong to a different pilot",
    )
    folder = a.root / "eval" / f"{a.arm}-{a.step}"
    identity = dict(
        arm=a.arm,
        step=a.step,
        weights=info["adapter_sha"],
        pilot=sha(a.pilot / "data/manifest.json"),
        support=sha(a.pilot / "probe/manifest.json"),
    )
    prepare(folder, a.pilot, identity)
    generate(a, "probe", folder, ckpt, info["adapter_sha"])
    _, gt, _ = test_data(folder)
    require(np.array_equal(gt, test_data(a.pilot)[1]), "Evaluation masks differ from pilot")
    checks = []
    for seed in read(folder / "probe/protocol.json")["seeds"]:
        if not (folder / f"probe/results/lora/{seed}/result.json").exists():
            run(folder, "lora", seed)
        checks.append(verify_detector(folder, a.pilot, seed, gt))
    summary = {
        k: dict(mean=mean(r[k] for r in checks), sd=stdev(r[k] for r in checks))
        for k in checks[0]
        if k != "seed"
    }
    (folder / "localization.json").write_text(json.dumps(dict(results=checks, metrics=summary), indent=2))
    print("verified localization", a.arm, a.step, summary["ap_p"], flush=True)
    if a.step == FLOW["steps"]:
        # Keep the parent detector's allocator from competing with the Qwen subprocess.
        gc.collect()
        torch.cuda.empty_cache()
        generate(a, "data", folder, ckpt, info["adapter_sha"])
        rendered = score(folder, only_lora=True)
        require(
            Counter(r["split"] for r in rendered)
            == {
                "val": VALIDATION * len(RENDER_SEEDS),
                "holdout": HOLDOUT * len(RENDER_SEEDS),
            },
            "Unexpected split counts",
        )
        with (folder / "edits.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rendered for k in row)))
            writer.writeheader()
            writer.writerows(rendered)
    print("verified evaluation", a.arm, a.step, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "root", "qwen-python"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=["lfp", "global"], required=True)
    p.add_argument(
        "--step", type=int, choices=[FLOW["lora"]["early"][0], FLOW["steps"]], default=FLOW["steps"]
    )
    evaluate(p.parse_args())
