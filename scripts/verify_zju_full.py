"""Verify a full CFG study and separate edit diagnostics from real localization AP."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from zju_common import deterministic, digest, hash_bytes, pixel_ap, read, require, write_csv
from zju_edit_metrics import diagnostics, pixels
from zju_loc_data import check_test, tensor, test_data
from zju_maskbank import validate_rotation
from zju_pairs import CLASSES
from zju_protocol import HOLDOUT, bank_plan, learning_rate, make_schedule


def verify_manifest(root, plan):
    manifest = root / "sets/manifest.json"
    summary = read(root / "sets/verified.json")
    require(
        digest(manifest) == summary["manifest_sha"]
        and digest(root / "protocol.json") == summary["protocol_sha"],
        manifest,
    )
    rows = read(manifest)
    validate_rotation(rows, plan["ids_per_pattern"])
    require(len(rows) == len({r["key"] for r in rows}) == plan["positives"], "Incorrect bank size")
    return rows


def edit_for_key(job):
    root, m, scales = job
    outputs = []
    for s in scales:
        d = root / "sets" / f"cfg-{s}" / "fabric" / m["label"]
        name = str(m["number"]) + ".png"
        image = d / "image" / name
        require(digest(image) == m["renders"][str(s)]["file_sha"], image)
        x, alpha = pixels(image)
        ref, _ = pixels(d / "ori" / name)
        mask = np.asarray(Image.open(d / "mask" / name)) > 0
        require(
            hash_bytes(ref.astype("uint8")) == m["base_sha"] and hash_bytes(mask) == m["mask_sha"],
            m["key"],
        )
        scores = diagnostics(x, alpha, ref, mask)
        require(all(np.isfinite(v) for v in scores.values()), m["key"])
        outputs.append(
            dict(
                cfg=s,
                key=m["key"],
                label=m["label"],
                base=m["base"],
                number=m["number"],
                seed=m["seed"],
                **scores,
            )
        )
    return outputs


def edit_scores(root, workers):
    plan = bank_plan(root / "protocol.json")
    rows = verify_manifest(root, plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [
            rec
            for batch in pool.map(edit_for_key, ((root, r, plan["scales"]) for r in rows), chunksize=8)
            for rec in batch
        ]
    summary = []
    for label in ["all", *CLASSES]:
        for scale in plan["scales"]:
            part = [r for r in records if r["cfg"] == scale and (r["label"] == label or label == "all")]
            require(
                len(part) == (plan["positives"] if label == "all" else plan["ids_per_pattern"]), label
            )
            row = dict(label=label, cfg=scale, n=len(part))
            for field in ["inside", "outside", "far", "gain", "edit_ap", "pink_fraction", "tint", "area"]:
                row[field] = mean(r[field] for r in part)
            row["far_above_10"] = sum(r["far"] > 10 for r in part)
            row["any_magenta"] = sum(r["pink_fraction"] > 0 for r in part)
            row["alpha_min"] = min(r["alpha_min"] for r in part)
            summary.append(row)
            if label == "all":
                print(row, flush=True)
    write_csv(root / "edits.csv", records)
    write_csv(root / "edits_summary.csv", summary)


def localization(root, pilot, replay):
    plan = bank_plan(root / "protocol.json")
    rows = verify_manifest(root, plan)
    meta = read(root / "sets/verified.json")
    images, gt, labels = test_data(pilot)
    test_hashes = [hash_bytes(x) for x in images]
    check_test(test_hashes, gt)
    gt_hashes = {hash_bytes(m) for m in gt if m.any()}
    for r in rows:
        require(r["mask_sha"] not in gt_hashes and r["base_sha"] not in test_hashes, r["key"])
        require(not any(v["rgb_sha"] in test_hashes for v in r["renders"].values()), r["key"])
    areas = gt.mean((1, 2))
    small = areas <= 0.2
    large = (areas > 0.2) | (areas == 0)
    require(small.sum() + large.sum() == len(gt) + HOLDOUT, "Area grouping")
    denom = {
        label: dict(
            anomalous=int(((labels == label) & (areas > 0)).sum()),
            normal=int(((labels == label) & (areas == 0)).sum()),
            pixels=int(gt[labels == label].sum()),
        )
        for label in CLASSES
    }
    init = {}
    records = []
    if replay:
        from unet_utils.model_unet import DiscriminativeSubNetwork

        deterministic()
        test = tensor(images)
    for s in plan["scales"]:
        for seed in plan["seeds"]:
            d = root / "localization" / f"cfg-{s}" / str(seed)
            stats = read(d / "result.json")
            require(stats["deterministic"] and stats["resize_backward"] == "separable_fp32", d)
            require(
                (stats["scale"], stats["seed"], stats["steps"], stats["epoch"])
                == (s, seed, plan["steps"], plan["epochs"]),
                d,
            )
            require(stats["test_sha"] == test_hashes and stats["gt_sha"] == hash_bytes(gt), d)
            require(
                stats["manifest_sha"] == meta["manifest_sha"]
                and stats["protocol_sha"] == meta["protocol_sha"],
                d,
            )
            require(
                stats["schedule_sha"]
                == hash_bytes(
                    make_schedule(plan["positives"], plan["epochs"], seed, plan["positives_per_batch"])
                ),
                d,
            )
            common = (stats["full_init"], stats["pair_sha"], stats["schedule_sha"])
            require(init.setdefault(seed, common) == common, "Initialization or exposure mismatch")
            for name, k in [
                ("scores.npy", "prediction_sha"),
                ("final.pt", "checkpoint_sha"),
                ("last.pt", "state_sha"),
            ]:
                require(digest(d / name) == stats[k], d / name)
            ck = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
            require(all(stats[k] == v for k, v in ck["signature"].items()), d)
            require(
                ck["epoch"] == plan["epochs"]
                and len(ck["loss"]) == plan["steps"]
                and np.isfinite(ck["loss"]).all(),
                d,
            )
            require(
                ck["scheduler"]["last_epoch"] == plan["epochs"]
                and stats["learning_rates"] == ck["learning_rates"],
                d,
            )
            np.testing.assert_allclose(
                ck["learning_rates"], [learning_rate(plan, i) for i in range(plan["epochs"])], rtol=1e-12
            )
            state = ck["optimizer"]["state"]
            require(len(state) > 0 and all(int(v["step"]) == plan["steps"] for v in state.values()), d)
            final = torch.load(d / "final.pt", map_location="cpu", weights_only=True)
            require(
                final.keys() == ck["model"].keys()
                and all(torch.equal(v, ck["model"][k]) for k, v in final.items()),
                d,
            )
            del ck, state
            scores = np.load(d / "scores.npy", allow_pickle=False)
            require(scores.shape == gt.shape and np.isfinite(scores).all(), d)
            if replay:
                net = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64)
                net.load_state_dict(final, strict=True)
                net.eval().cuda()
                with torch.no_grad():
                    repeated = torch.cat([net(x).softmax(1)[:, 1] for x in test.split(4)]).cpu().numpy()
                err = float(np.abs(scores - repeated).max())
                require(err < 1e-5, f"{d} replay mismatch {err}")
                del net, repeated
            else:
                err = None
            metrics = stats["metrics"]
            ap = pixel_ap(gt, scores)
            require(
                abs(ap - metrics["ap_p"]) < 1e-10
                and abs(roc_auc_score(gt.ravel(), scores.ravel()) - metrics["auroc_p"]) < 1e-10,
                d,
            )
            by_label = {
                label: pixel_ap(gt[labels == label], scores[labels == label]) for label in CLASSES
            }
            require(all(abs(by_label[k] - metrics["class_ap"][k]) < 1e-10 for k in CLASSES), d)
            records.append(
                dict(
                    cfg=s,
                    seed=seed,
                    **{k: metrics[k] for k in ("ap_p", "auroc_p", "f1_p", "pro", "auroc_i")},
                    small_ap=pixel_ap(gt[small], scores[small]),
                    large_ap=pixel_ap(gt[large], scores[large]),
                    **by_label,
                    recomputed_ap=ap,
                    max_replay_error=err,
                )
            )
            print("verified", s, seed, "AP", round(ap * 100, 3), "max score difference", err, flush=True)
    summary = []
    for s in plan["scales"]:
        subset = [r for r in records if r["cfg"] == s]
        for field in ["ap_p", "auroc_p", "f1_p", "pro", "auroc_i", "small_ap", "large_ap", *CLASSES]:
            v = [r[field] for r in subset]
            summary.append(
                dict(
                    cfg=s,
                    metric=field,
                    mean=mean(v),
                    sample_sd=stdev(v) if len(v) > 1 else None,
                    n=len(v),
                )
            )
    write_csv(root / "localization.csv", records)
    write_csv(root / "localization_summary.csv", summary)
    result = dict(
        runs=len(records),
        test=len(images),
        test_pixels=gt.size,
        positive_pixels=int(gt.sum()),
        per_fabric=denom,
        primary="ap_p",
        test_intersections=0,
        max_ap_delta=max(abs(r["ap_p"] - r["recomputed_ap"]) for r in records),
        max_prediction_delta=max(r["max_replay_error"] for r in records) if replay else None,
    )
    (root / "verified.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["edits", "localization"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pilot", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if a.action == "edits":
        edit_scores(a.root, a.workers)
    else:
        if not a.pilot:
            ap.error("Specify --pilot to reconstruct the real test set")
        localization(a.root, a.pilot, a.replay)
