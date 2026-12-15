"""Independently replay and aggregate the fixed-final ZJU four-pattern classifiers."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torchvision.models import resnet34

from zju_classification import real_data, test_groups, class_order
from zju_cls_engine import check_input, pretrained, init_model, model_hash, normalized, layout
from zju_full_bank import read, require
from zju_full_detector import deterministic
from zju_maskbank import digest


def write(path, rows):
    temp = path.with_suffix(".new")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def paired_keys(root, plan):
    initial = {}
    w = pretrained(root)
    for seed in plan["seeds"]:
        net = init_model(w, seed)
        order = class_order(2000, 5, 8, 40).numpy()
        require(order.shape == (40, 1250, 8), seed)
        for epoch in order:
            require(np.all(np.bincount(epoch.ravel(), minlength=2000) == 5), "Dropped sample")
        initial[seed] = (model_hash(net), hashlib.sha256(order.tobytes()).hexdigest())
    return initial


def validate(root, pilot):
    plan = read(root / "protocol.json")
    info = read(root / "inputs/manifest.json")
    require(info["bank_sha"] == digest(root.parent / "sets/manifest.json"), "Changed source image index")
    for name in info["files"]:
        check_input(root, name)
    rows, test = real_data(pilot)
    require(
        read(root / "inputs/test_rows.json") == rows
        and np.array_equal(test, np.load(root / "inputs/test.npy")),
        "Changed real image or label",
    )
    colors = {r["sha"] for r in rows}
    for method in plan["methods"]:
        data = np.load(root / "inputs" / (method + ".npy"), mmap_mode="r", allow_pickle=False)
        require(data.shape == (2000, 256, 256, 3), "Incorrect training bank")
        for i, r in enumerate(read(root.parent / "sets/manifest.json")):
            key = r["base_sha"] if method == "base" else r["renders"][method[-1]]["rgb_sha"]
            require(
                hashlib.sha256(data[i].tobytes()).hexdigest() == key and key not in colors, "RGB mismatch"
            )
            require(r["label"] == plan["classes"][i // 500] and r["number"] == i % 500, "Index mismatch")
    return plan, rows, test


def verify_state(root, d, initial, method, seed):
    result = read(d / "result.json")
    require((result["method"], result["seed"]) == (method, seed), d)
    require((result["init"], result["schedule"]) == initial[seed], d)
    require(
        result["input_manifest"] == digest(root / "inputs/manifest.json")
        and result["protocol"] == digest(root / "protocol.json"),
        d,
    )
    for name, key in [("last.pt", "state_sha"), ("final.pt", "final_sha"), ("logits.npy", "logits_sha")]:
        require(digest(d / name) == result[key], d / name)
    state = torch.load(d / "last.pt", map_location="cpu", weights_only=True)
    final = torch.load(d / "final.pt", map_location="cpu", weights_only=True)
    require(all(result[k] == v for k, v in state["signature"].items()), "Checkpoint signature changed")
    require(
        final.keys() == state["net"].keys()
        and all(torch.equal(v, state["net"][k]) for k, v in final.items()),
        "Model mismatch",
    )
    require(
        state["steps"] == 50000 and state["history"] == result["train"] and len(result["train"]) == 40, d
    )
    for i, row in enumerate(state["history"]):
        expected = 1e-4 if i < 32 else (2e-5 if i < 36 else 4e-6)
        require(
            (row["epoch"], row["steps"]) == (i + 1, (i + 1) * 1250)
            and math.isclose(row["lr"], expected, rel_tol=1e-10),
            d,
        )
        require(math.isfinite(row["loss"]) and 0 <= row["train_acc"] <= 1, d)
    opt = state["opt"]
    require(len(opt["state"]) == len(opt["param_groups"][0]["params"]) > 0, d)
    require(math.isclose(float(opt["param_groups"][0]["lr"]), 4e-6, rel_tol=1e-6), d)
    require(all(int(s["step"]) == 50000 for s in opt["state"].values()), d)
    require(all(int(v) == 50000 for k, v in final.items() if k.endswith("num_batches_tracked")), d)
    return result, final


@torch.no_grad()
def replay(model, x):
    model.eval()
    return torch.cat([model(chunk.permute(0, 3, 1, 2)) for chunk in x.split([48, 36, 36])]).cpu().numpy()


def aggregate(root, pilot, also_cpu):
    deterministic()
    protocol, rows, test = validate(root, pilot)
    test_gpu = normalized(test)
    real_cpu = torch.from_numpy(test).float().div_(255.0)
    labels = protocol["classes"]
    groups = test_groups(rows)
    require([len(v) for v in groups.values()] == [36, 48, 36, 36], "Unexpected test splits")
    truth = np.array([labels.index(r["label"]) for r in rows])
    expected = paired_keys(root, protocol)
    keys = []
    scores = []
    confusions = []
    audit = []
    for method in protocol["methods"]:
        for seed in protocol["seeds"]:
            d = root / "runs" / method / str(seed)
            result, weights = verify_state(root, d, expected, method, seed)
            logits = np.load(d / "logits.npy", allow_pickle=False)
            require(logits.shape == (120, 4) and np.isfinite(logits).all(), d)
            model = resnet34(weights=None, num_classes=4)
            model.load_state_dict(weights, strict=True)
            require(model_hash(model) == result["model_state_hash"], d)
            predicted = logits.argmax(1)
            cpu_pred = replay(model, real_cpu).argmax(1) if also_cpu else None
            repeated = replay(layout(model), test_gpu)
            delta = float(np.max(np.abs(logits - repeated)))
            require(delta < 1e-4 and np.array_equal(predicted, repeated.argmax(1)), d)
            primary = groups["primary"]
            n_match = int((predicted[primary] == predicted[groups["filled"]]).sum())
            require(n_match == result["metrics"]["filled_same_prediction"], d)
            audit.append(
                dict(
                    method=method,
                    seed=seed,
                    max_gpu_error=delta,
                    steps=50000,
                    cpu_disagreements=int((cpu_pred != predicted).sum()) if also_cpu else None,
                )
            )
            for group, ids in groups.items():
                y = truth[ids]
                pred = predicted[ids]
                matrix = confusion_matrix(y, pred, labels=list(range(4)))
                accuracy = float((pred == y).mean())
                macro = float(f1_score(y, pred, average="macro", labels=list(range(4)), zero_division=0))
                info = result["metrics"][group]
                require(
                    matrix.tolist() == info["confusion"]
                    and abs(accuracy - info["accuracy"]) < 1e-12
                    and abs(macro - info["macro_f1"]) < 1e-12,
                    d,
                )
                recall = np.diag(matrix) / matrix.sum(1)
                require(np.allclose(info["recall"], recall), d)
                scores.append(
                    dict(
                        method=method,
                        seed=seed,
                        group=group,
                        n=len(ids),
                        correct=int((y == pred).sum()),
                        accuracy=accuracy,
                        macro_f1=macro,
                        **dict(zip(labels, recall)),
                        unchanged_after_fill=n_match / 36 if group == "primary" else ""
                    )
                )
                for i, name in enumerate(labels):
                    confusions.append(
                        dict(
                            method=method,
                            seed=seed,
                            group=group,
                            truth=name,
                            **dict(zip(labels, matrix[i]))
                        )
                    )
            for i, r in enumerate(rows):
                keys.append(
                    dict(
                        method=method,
                        seed=seed,
                        group=r["split"],
                        image=r["key"],
                        truth=r["label"],
                        prediction=labels[predicted[i]],
                        correct=int(predicted[i] == truth[i]),
                        cpu_prediction=labels[cpu_pred[i]] if also_cpu else "",
                        **{"logit_" + k: float(v) for k, v in zip(labels, logits[i])}
                    )
                )
            print(
                "verified",
                method,
                seed,
                "correct",
                result["metrics"]["primary"]["correct"],
                "max delta",
                delta,
                "CPU differences",
                audit[-1]["cpu_disagreements"],
                flush=True,
            )
            del model, weights
    summary = []
    for method in protocol["methods"]:
        for group in groups:
            selected = [r for r in scores if r["method"] == method and r["group"] == group]
            require(len(selected) == 5, "Need five paired seeds")
            fields = ["accuracy", "macro_f1", *labels] + (
                ["unchanged_after_fill"] if group == "primary" else []
            )
            for field in fields:
                v = [r[field] for r in selected]
                summary.append(
                    dict(
                        method=method,
                        group=group,
                        metric=field,
                        mean=mean(v),
                        sd=stdev(v),
                        seeds=len(v),
                        images_per_seed=selected[0]["n"],
                    )
                )
            print(method, group, summary[-len(fields)]["mean"], summary[-len(fields)]["sd"])
    for name, data in [
        ("per_seed", scores),
        ("predictions", keys),
        ("confusion", confusions),
        ("replay", audit),
        ("summary", summary),
    ]:
        write(root / (name + ".csv"), data)
    proof = dict(
        runs=len(audit),
        rendered_inputs=6000,
        normal_control_unique_inputs=16,
        steps=sum(r["steps"] for r in audit),
        test_cases=len(rows),
        gpu_logit_max_delta=max(r["max_gpu_error"] for r in audit),
        cpu_label_differences=sum(r["cpu_disagreements"] for r in audit) if also_cpu else None,
        gpu_label_differences=0,
        paired_seeds=protocol["seeds"],
        protocol_sha256=digest(root / "protocol.json"),
        source_manifest_sha256=digest(root / "inputs/manifest.json"),
    )
    (root / "verified.json").write_text(json.dumps(proof, indent=2))
    print(proof)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--also-cpu", action="store_true")
    aggregate(**vars(ap.parse_args()))
