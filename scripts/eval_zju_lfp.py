"""Render only an adapted checkpoint and repeat the fixed 3-seed real localization probe.

Run in the CRISP environment with its checkout on PYTHONPATH. Only the render
subprocess uses the Qwen environment. Never write into the reference pilot.
"""

import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image

from score_zju_edits import score
from verify_zju_pilot import pixel_ap
from zju_localization_probe import run, sha, training_data, test_data

SEEDS = (0, 7, 42)


def read(path):
    return json.loads(path.read_text())


def check_render(dest, data, weights, expected):
    launch = read(dest / "launch.json")
    assert launch["sha256"] == weights and launch["steps"] == 40 and launch["only_lora"]
    assert launch["manifest_sha256"] == sha(data / "manifest.json") and launch["seeds"] == [42, 43]
    manifest = read(data / "manifest.json")
    rows = [r for split in ("val", "holdout", "support") for r in manifest if r["split"] == split]
    records = [json.loads(line) for line in (dest / "records.jsonl").read_text().splitlines()]
    seen = {(z["key"], z["seed"]): z for z in records}
    assert len(seen) == len(records) == len(rows) * 2 == expected
    for i, r in enumerate(rows):
        key = r["key"]
        guide = "guide.png" if r["split"] == "val" else "base_guide.png"
        pixels = Image.open(data / "pairs" / key / guide).convert("RGBA").tobytes()
        for seed in [42, 43]:
            z = seen[key, seed]
            assert z["prompt"] == r["caption"] and z["condition_sha"] == hashlib.sha256(pixels).hexdigest()
            assert (z["actual_seed"], z["steps"], z["slots"], z["mode"]) == (
                seed * 1000 + i,
                40,
                64,
                "lora",
            )
            assert sha(dest / "lora" / str(seed) / (key + ".png")) == z["sha256"]


def generate(a, sub, folder, ckpt, weights):
    data = folder / sub
    dest = (folder if sub == "data" else folder / "probe") / "qwen_control"
    expected = 96 if sub == "data" else 48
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
    (stage / "source.json").write_text(json.dumps(identity, indent=2))
    stage.rename(folder)


def verify_detector(folder, pilot, seed, gt):
    base = read(pilot / f"probe/results/lora/{seed}/result.json")
    here = folder / f"probe/results/lora/{seed}"
    result = read(here / "result.json")
    assert (result["seed"], result["steps"], result["mode"]) == (seed, 240, "lora")
    assert len(result["loss"]) == 240 and np.isfinite(result["loss"]).all()
    assert sha(here / "final.pt") == result["checkpoint_sha"]
    assert sha(here / "scores.npy") == result["prediction_sha"]
    for key in ("init", "schedule_sha", "test_sha", "protocol_sha"):
        assert result[key] == base[key]
    assert sha(folder / "probe/protocol.json") == result["protocol_sha"]
    assert result["records"] == training_data(folder, "lora")[3]
    assert len(result["records"]) == 48 and len(base["records"]) == 48
    for a, b in zip(result["records"], base["records"]):
        for k in ("base_sha", "label_sha", "key", "render_seed"):
            assert a[k] == b[k]
    scores = np.load(here / "scores.npy", allow_pickle=False)
    assert gt.shape == scores.shape == (72, 256, 256)
    metrics = result["metrics"]
    ap = pixel_ap(gt, scores)
    assert abs(ap - metrics["ap_p"]) < 1e-10
    areas = gt.mean((1, 2))
    ids = areas <= 0.2
    assert ids.sum() == 67 and (areas > 0).sum() == 36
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
    if not __debug__:
        raise RuntimeError("Assertions required")
    ckpt = a.root / a.arm / f"step-{a.step:05}"
    info = read(ckpt / "validation.json")
    assert info["step"] == a.step
    assert info["adapter_sha"] == sha(ckpt / "pytorch_lora_weights.safetensors")
    assert info["state_sha"] == sha(ckpt / "state.pt")
    assert read(ckpt.parent / "config.json")["objective"] == a.arm
    assert read(a.root / "inputs/views.json")["source_sha256"] == sha(a.pilot / "data/manifest.json")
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
    assert np.array_equal(gt, test_data(a.pilot)[1])
    checks = []
    for seed in SEEDS:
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
    if a.step == 8000:
        # Keep the parent detector's allocator from competing with the Qwen subprocess.
        gc.collect()
        torch.cuda.empty_cache()
        generate(a, "data", folder, ckpt, info["adapter_sha"])
        rendered = score(folder, only_lora=True)
        assert Counter(r["split"] for r in rendered) == {"val": 24, "holdout": 72}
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
    p.add_argument("--step", type=int, choices=[120, 8000], default=8000)
    evaluate(p.parse_args())
