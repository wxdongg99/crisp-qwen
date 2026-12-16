"""Exploratory post-hoc diagnostics using CRISP's existing 20% mask-area switch."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from zju_common import pixel_ap, require
from zju_loc_data import test_data
from zju_protocol import HOLDOUT


def analyze(root):
    _, gt, classes = test_data(root)
    areas = gt.mean((1, 2))
    tests = {"le20": areas <= 0.2, "gt20": (areas > 0.2) | (areas == 0)}
    require(
        (areas[:HOLDOUT] > 0).all() and (areas[HOLDOUT:] == 0).all(), "Anomalies must precede normals"
    )
    with (root / "localization.csv").open() as f:
        runs = list(csv.DictReader(f))
    rows = []
    for run in runs:
        mode, seed = run["mode"], run["seed"]
        scores = np.load(root / "probe/results" / mode / seed / "scores.npy", allow_pickle=False)
        for key, ids in tests.items():
            rows.append(
                dict(
                    mode=mode,
                    seed=seed,
                    size=key,
                    abnormal=int((areas[ids] > 0).sum()),
                    normal=int((areas[ids] == 0).sum()),
                    pixels=int(gt[ids].sum()),
                    ap_p=pixel_ap(gt[ids], scores[ids]),
                )
            )
    with (root / "localization_size.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (root / "edits.csv").open() as f:
        rendered = [r for r in csv.DictReader(f) if r["split"] == "holdout"]
    names = sorted({r["key"] for r in rendered})
    require(
        len(names) == 36 and [k.split("_")[0] for k in names] == list(classes[:36]),
        "Mismatch between filenames and classes",
    )
    results = {}
    for mode in ("ldm", "lora", "tokens", "qwen", "recon"):
        data = sorted((r for r in rendered if r["mode"] == mode), key=lambda r: (r["key"], r["seed"]))
        require(
            [(r["key"], r["seed"]) for r in data] == [(k, s) for k in names for s in ("42", "43")],
            "Unpaired generation seeds",
        )
        results[mode] = {
            k: np.array([float(r[k]) for r in data]).reshape(36, 2)
            for k in ["area", "edit_ap", "far", "inside"]
        }
        require(np.allclose(results[mode]["area"], areas[:36, None]), "Inconsistent mask areas")
    rng = np.random.default_rng(23)
    report = {}
    for key, ids in dict(all=np.ones(36, bool), le20=tests["le20"][:36], gt20=tests["gt20"][:36]).items():
        # Resample masks within fabrics, keeping both seeds and both methods together.
        subsets = [
            np.flatnonzero((classes[:36] == label) & ids) for label in sorted(set(classes[:36][ids]))
        ]
        indices = np.concatenate([rng.choice(v, (10000, len(v))) for v in subsets], axis=1)
        stats = {}
        for mode, group in results.items():
            stats[mode] = dict(
                edit_ap=float(group["edit_ap"][ids].mean()),
                far=float(group["far"][ids].mean()),
                median_far=float(np.median(group["far"][ids])),
                inside=float(group["inside"][ids].mean()),
                over10=int((group["far"][ids] > 10).sum()),
            )
        difference = (results["lora"]["edit_ap"] - results["ldm"]["edit_ap"]).mean(1)
        ci = np.percentile(difference[indices].mean(1), [2.5, 97.5])
        report[key] = dict(
            n=int(ids.sum()),
            models=stats,
            lora_minus_ldm=float(difference[ids].mean()),
            edit_ap_wins=int((difference[ids] > 0).sum()),
            bootstrap=ci.tolist(),
        )
    (root / "edit_size.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, ids in tests.items():
        print(key, dict(abnormal=int((areas[ids] > 0).sum()), normal=int((areas[ids] == 0).sum())))
        for mode in dict.fromkeys(r["mode"] for r in runs):
            values = [r["ap_p"] * 100 for r in rows if r["mode"] == mode and r["size"] == key]
            print(mode, round(np.mean(values), 3), round(np.std(values, ddof=1), 3))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
