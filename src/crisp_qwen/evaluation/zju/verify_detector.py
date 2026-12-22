"""Verify a full CFG study and separate edit diagnostics from real localization AP."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from PIL import Image

from crisp_qwen.core.io import atomic_json, read, require, write_csv
from crisp_qwen.core.tensors import deterministic
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.metrics import pixel_ap
from crisp_qwen.evaluation.zju.edits import diagnostics, pixels
from crisp_qwen.evaluation.zju.localization import area_ap, check_test, tensor, test_data
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.data.zju.protocol import (
    PRIMARY_LOCALIZATION,
    SMALL_AREA,
    bank_plan,
    check_classifier_cohort,
    learning_rate,
    make_schedule,
)
from crisp_qwen.data.zju.sets import GeneratedSet, fabric, setting_name


def edit_for_key(job):
    root, m, scales = job
    outputs = []
    for s in scales:
        d = fabric(root, m, s)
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
    data_set = GeneratedSet.for_run(root, plan)
    rows = data_set.rows
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [
            rec
            for batch in pool.map(
                edit_for_key, ((data_set.path, r, plan["scales"]) for r in rows), chunksize=8
            )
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


def verified_model(d, stats, plan):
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
    return final


def replay_error(d, final, test, scores):
    from unet_utils.model_unet import DiscriminativeSubNetwork

    net = DiscriminativeSubNetwork(in_channels=3, out_channels=2, base_channels=64)
    net.load_state_dict(final, strict=True)
    net.eval().cuda()
    with torch.no_grad():
        repeated = torch.cat([net(x).softmax(1)[:, 1] for x in test.split(4)]).cpu().numpy()
    err = float(np.abs(scores - repeated).max())
    require(err < 1e-5, f"{d} replay mismatch {err}")
    del net, repeated
    return err


def score_map(d, metrics, gt, scores, labels):
    from sklearn.metrics import roc_auc_score

    ap = pixel_ap(gt, scores)
    require(
        abs(ap - metrics["ap_p"]) < 1e-10
        and abs(roc_auc_score(gt.ravel(), scores.ravel()) - metrics["auroc_p"]) < 1e-10,
        d,
    )
    by_label = {label: pixel_ap(gt[labels == label], scores[labels == label]) for label in CLASSES}
    require(all(abs(by_label[k] - metrics["class_ap"][k]) < 1e-10 for k in CLASSES), d)
    return ap, by_label


def write_localization(root, plan, records, gt, denom, replay):
    summary = []
    for s in plan["scales"]:
        subset = [r for r in records if r["cfg"] == s]
        for field in [*PRIMARY_LOCALIZATION, "ap_p", "auroc_p", "f1_p", "auroc_i", "large_ap", *CLASSES]:
            v = [r[field] for r in subset]
            if all(x is None for x in v):
                continue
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
        test=len(gt),
        test_pixels=gt.size,
        positive_pixels=int(gt.sum()),
        per_fabric=denom,
        primary=list(PRIMARY_LOCALIZATION),
        localization_sha=digest(root / "localization.csv"),
        small_defects=int(((gt.mean((1, 2)) > 0) & (gt.mean((1, 2)) <= SMALL_AREA)).sum()),
        area_threshold=SMALL_AREA,
        test_intersections=0,
        max_ap_delta=max(abs(r["ap_p"] - r["recomputed_ap"]) for r in records),
        max_prediction_delta=max(r["max_replay_error"] for r in records) if replay else None,
    )
    atomic_json(root / "verified.json", result)
    print(result)


def verify_run(d, plan, s, seed, root, test_hashes, gt, data_set, init):
    stats = read(d / "result.json")
    require(stats["deterministic"] and stats["resize_backward"] == "separable_fp32", d)
    require(
        (stats["scale"], stats["seed"], stats["steps"], stats["epoch"])
        == (s, seed, plan["steps"], plan["epochs"]),
        d,
    )
    require(stats["test_sha"] == test_hashes and stats["gt_sha"] == hash_bytes(gt), d)
    require(
        stats["manifest_sha"] == data_set.sha and stats["protocol_sha"] == digest(root / "protocol.json"),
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
    return stats


def localization(root, pilot, replay):
    plan = bank_plan(root / "protocol.json")
    data_set = GeneratedSet.for_run(root, plan)
    rows = data_set.rows
    images, gt, labels = test_data(pilot)
    test_hashes = [hash_bytes(x) for x in images]
    check_test(test_hashes, gt)
    check_classifier_cohort(plan, test_hashes)
    gt_hashes = {hash_bytes(m) for m in gt if m.any()}
    for r in rows:
        require(r["mask_sha"] not in gt_hashes and r["base_sha"] not in test_hashes, r["key"])
        require(not any(v["rgb_sha"] in test_hashes for v in r["renders"].values()), r["key"])
    areas = gt.mean((1, 2))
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
    test = None
    if replay:
        deterministic()
        test = tensor(images)
    for s in plan["scales"]:
        for seed in plan["seeds"]:
            d = root / "localization" / setting_name(s) / str(seed)
            stats = verify_run(d, plan, s, seed, root, test_hashes, gt, data_set, init)
            final = verified_model(d, stats, plan)
            scores = np.load(d / "scores.npy", allow_pickle=False)
            require(scores.shape == gt.shape and np.isfinite(scores).all(), d)
            if replay:
                err = replay_error(d, final, test, scores)
            else:
                err = None
            metrics = stats["metrics"]
            ap, by_label = score_map(d, metrics, gt, scores, labels)
            records.append(
                dict(
                    cfg=s,
                    seed=seed,
                    **{k: metrics[k] for k in ("ap_p", "auroc_p", "f1_p", "pro", "auroc_i")},
                    macro_ap=mean(by_label.values()),
                    **area_ap(gt, scores),
                    **by_label,
                    recomputed_ap=ap,
                    max_replay_error=err,
                )
            )
            print(
                "verified",
                s,
                seed,
                {k: records[-1][k] for k in PRIMARY_LOCALIZATION},
                "max score difference",
                err,
                flush=True,
            )
    write_localization(root, plan, records, gt, denom, replay)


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
