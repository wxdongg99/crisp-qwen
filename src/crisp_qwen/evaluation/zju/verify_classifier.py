"""Independently replay and aggregate the selected ZJU four-pattern classifiers."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torchvision.models import resnet34

from crisp_qwen.evaluation.zju.panels import (
    class_metrics,
    class_order,
    final_results,
    method_scale,
    real_data,
    selection_labels,
    test_batches,
    test_groups,
    winning_epoch,
)
from crisp_qwen.evaluation.zju.engine import (
    check_input,
    init_model,
    layout,
    model_hash,
    normalized,
    pretrained,
)
from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.tensors import deterministic
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import write_csv as write
from crisp_qwen.data.zju.cohort_ids import HOLDOUT, VALIDATION
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.data.zju.protocol import classifier_run, learning_rate
from crisp_qwen.data.zju.sets import GeneratedSet


def paired_keys(root, plan):
    initial = {}
    w = pretrained(root)
    for seed in plan["seeds"]:
        net = init_model(w, seed)
        order = class_order(
            plan["input_rows"], plan["repeat"], plan["batch_size"], plan["epochs"]
        ).numpy()
        require(order.shape == (plan["epochs"], plan["steps_per_epoch"], plan["batch_size"]), seed)
        for epoch in order:
            require(
                np.all(np.bincount(epoch.ravel(), minlength=plan["input_rows"]) == plan["repeat"]),
                "Dropped sample",
            )
        initial[seed] = (model_hash(net), hashlib.sha256(order.tobytes()).hexdigest())
    return initial


def validate(root, pilot):
    plan = classifier_run(root)
    per = plan["ids_per_pattern"]
    info = read(root / "inputs/manifest.json")
    data_set = GeneratedSet(info.get("set_dir", root.parent / "sets"))
    require(
        info["bank_sha"] == data_set.sha and len(data_set.rows) == plan["input_rows"],
        "Changed source image index",
    )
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
        require(data.shape == (plan["input_rows"], SIZE, SIZE, 3), "Incorrect training bank")
        for i, r in enumerate(data_set.rows):
            key = (
                r["base_sha"]
                if method == "base"
                else r["renders"][method_scale(method, r["renders"])]["rgb_sha"]
            )
            require(
                hashlib.sha256(data[i].tobytes()).hexdigest() == key and key not in colors, "RGB mismatch"
            )
            require(r["label"] == plan["classes"][i // per] and r["number"] == i % per, "Index mismatch")
    return plan, rows, test


def verify_state(root, d, initial, method, seed, plan=None):
    plan = plan or classifier_run(root)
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
        state["steps"] == plan["steps"]
        and state["history"] == result["train"]
        and len(result["train"]) == plan["epochs"],
        d,
    )
    for i, row in enumerate(state["history"]):
        expected = learning_rate(plan, i)
        require(
            (row["epoch"], row["steps"]) == (i + 1, (i + 1) * plan["steps_per_epoch"])
            and math.isclose(row["lr"], expected, rel_tol=1e-10),
            d,
        )
        require(math.isfinite(row["loss"]) and 0 <= row["train_acc"] <= 1, d)
    opt = state["opt"]
    require(len(opt["state"]) == len(opt["param_groups"][0]["params"]) > 0, d)
    require(
        math.isclose(
            float(opt["param_groups"][0]["lr"]), learning_rate(plan, plan["epochs"] - 1), rel_tol=1e-6
        ),
        d,
    )
    require(all(int(s["step"]) == plan["steps"] for s in opt["state"].values()), d)
    require(
        all(int(v) == plan["steps"] for k, v in final.items() if k.endswith("num_batches_tracked")), d
    )
    if plan["selection"] == "best_test":
        return result, verify_winner(root, d, result, state, plan)
    require("best_sha" not in result, "Unexpected best-epoch receipt in final-only run")
    return result, final


def verify_winner(root, d, result, state, plan):
    rows = read(check_input(root, "test_rows.json"))
    truth = selection_labels(rows)
    winner = winning_epoch(state["history"], truth)
    require(
        result["selection"] == "best_test"
        and result["selection_group"] == "legacy"
        and result["selected_epoch"] == winner["epoch"],
        "Wrong selected epoch",
    )
    require(digest(d / "best.pt") == state["best_sha"] == result["best_sha"], "Changed selected weights")
    best = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    require(
        best.keys() == state["net"].keys()
        and all(
            int(v) == winner["epoch"] * plan["steps_per_epoch"]
            for k, v in best.items()
            if k.endswith("num_batches_tracked")
        ),
        "Checkpoint epoch does not match BatchNorm counters",
    )
    require(digest(d / "final_logits.npy") == result["final_logits_sha"], "Changed final predictions")
    for filename, stats, expected in (
        ("logits.npy", "metrics", winner),
        ("final_logits.npy", "final_metrics", state["history"][-1]),
    ):
        logits = np.load(d / filename, allow_pickle=False)
        require(logits.shape == (len(rows), len(plan["classes"])) and np.isfinite(logits).all(), filename)
        pred = logits[: len(truth)].argmax(1)
        require(
            pred.tolist() == expected["validation_predictions"]
            and class_metrics(truth, pred) == result[stats]["legacy"],
            "Selected or final Top-1 mismatch",
        )
    return best


@torch.no_grad()
def replay(model, x, sizes=None):
    model.eval()
    return (
        torch.cat(
            [
                model(chunk.permute(0, 3, 1, 2))
                for chunk in x.split(sizes or [HOLDOUT + VALIDATION, HOLDOUT, HOLDOUT])
            ]
        )
        .cpu()
        .numpy()
    )


def check_group(info, y, pred, labels, d):
    from sklearn.metrics import confusion_matrix, f1_score

    matrix = confusion_matrix(y, pred, labels=list(range(len(labels))))
    accuracy = float((pred == y).mean())
    macro = float(f1_score(y, pred, average="macro", labels=list(range(len(labels))), zero_division=0))
    require(
        matrix.tolist() == info["confusion"]
        and abs(accuracy - info["accuracy"]) < 1e-12
        and abs(macro - info["macro_f1"]) < 1e-12,
        d,
    )
    recall = np.diag(matrix) / matrix.sum(1)
    require(np.allclose(info["recall"], recall), d)
    return matrix, accuracy, macro, recall


def summarize(protocol, groups, scores):
    labels = protocol["classes"]
    summary = []
    for method in protocol["methods"]:
        for group in groups:
            selected = [r for r in scores if r["method"] == method and r["group"] == group]
            require(len(selected) == len(protocol["seeds"]), "Missing paired seeds")
            fields = ["accuracy", "macro_f1", *labels] + (
                ["unchanged_after_fill"] if group == "primary" else []
            )
            if protocol["selection"] == "best_test" and group == "legacy":
                fields.extend(["best_accuracy_48", "best_minus_final"])
            for field in fields:
                v = [r[field] for r in selected]
                summary.append(
                    dict(
                        method=method,
                        group=group,
                        metric=field,
                        mean=mean(v),
                        sd=stdev(v) if len(v) > 1 else None,
                        seeds=len(v),
                        images_per_seed=selected[0]["n"],
                    )
                )
            print(method, group, summary[-len(fields)]["mean"], summary[-len(fields)]["sd"])
    return summary


def write_results(root, protocol, groups, rows, keys, scores, confusions, audit, also_cpu):
    summary = summarize(protocol, groups, scores)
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
        primary="final_holdout",
        primary_images=len(groups["primary"]),
        rendered_inputs=protocol["input_rows"] * sum(m != "base" for m in protocol["methods"]),
        normal_control_unique_inputs=read(root / "inputs/manifest.json")["methods"]
        .get("base", {})
        .get("distinct_rgb", 0),
        steps=sum(r["steps"] for r in audit),
        test_cases=len(rows),
        gpu_logit_max_delta=max(r["max_gpu_error"] for r in audit),
        cpu_label_differences=sum(r["cpu_disagreements"] for r in audit) if also_cpu else None,
        gpu_label_differences=0,
        paired_seeds=protocol["seeds"],
        protocol_sha256=digest(root / "protocol.json"),
        source_manifest_sha256=digest(root / "inputs/manifest.json"),
    )
    if protocol["selection"] == "best_test":
        proof.update(
            selection="best_test", selection_group="legacy", selection_images=len(groups["legacy"])
        )
    atomic_json(root / "verified.json", proof)
    print(proof)


def predict_and_compare(d, weights, result, real_cpu, test_gpu, sizes, labels, also_cpu, *, final=False):
    logits = np.load(d / ("final_logits.npy" if final else "logits.npy"), allow_pickle=False)
    require(logits.shape == (len(real_cpu), len(labels)) and np.isfinite(logits).all(), d)
    model = resnet34(weights=None, num_classes=len(labels))
    model.load_state_dict(weights, strict=True)
    if not final:
        require(model_hash(model) == result["model_state_hash"], d)
    predicted = logits.argmax(1)
    cpu_pred = replay(model, real_cpu, sizes).argmax(1) if also_cpu else None
    repeated = replay(layout(model), test_gpu, sizes)
    delta = float(np.max(np.abs(logits - repeated)))
    require(delta < 1e-4 and np.array_equal(predicted, repeated.argmax(1)), d)
    return logits, predicted, cpu_pred, delta


def per_group(result, labels, truth, predicted, groups, d):
    method, seed = result["method"], result["seed"]
    scores, confusions = [], []
    primary = groups["primary"]
    n_match = int((predicted[primary] == predicted[groups["filled"]]).sum())
    require(n_match == result["metrics"]["filled_same_prediction"], d)
    for group, ids in groups.items():
        y = truth[ids]
        pred = predicted[ids]
        matrix, accuracy, macro, recall = check_group(result["metrics"][group], y, pred, labels, d)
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
                unchanged_after_fill=n_match / len(primary) if group == "primary" else "",
            )
        )
        for i, name in enumerate(labels):
            confusions.append(
                dict(
                    method=method,
                    seed=seed,
                    group=group,
                    truth=name,
                    **dict(zip(labels, matrix[i])),
                )
            )
    return n_match, scores, confusions


def replay_run(d, weights, result, real_cpu, test_gpu, sizes, labels, also_cpu, rows):
    logits, predicted, cpu_pred, delta = predict_and_compare(
        d, weights, result, real_cpu, test_gpu, sizes, labels, also_cpu
    )
    metrics, diagnostic = final_results(d, result, rows)
    if result.get("selection") == "best_test":
        diagnostic["best_cpu_disagreements"] = int((cpu_pred != predicted).sum()) if also_cpu else None
        # The winner was replayed above. Build every primary table and prediction
        # from the separately saved final weights, including the 36-image slice.
        final = torch.load(d / "final.pt", map_location="cpu", weights_only=True)
        logits, predicted, cpu_pred, final_delta = predict_and_compare(
            d, final, result, real_cpu, test_gpu, sizes, labels, also_cpu, final=True
        )
        delta = max(delta, final_delta)
        del final
    return logits, predicted, cpu_pred, delta, metrics, diagnostic


def aggregate(root, pilot, also_cpu):
    deterministic()
    protocol, rows, test = validate(root, pilot)
    test_gpu = normalized(test)
    real_cpu = torch.from_numpy(test).float().div_(255.0)
    labels = protocol["classes"]
    groups = test_groups(rows)
    sizes = test_batches(rows)
    require(
        read(root / "inputs/manifest.json")["test"] == {k: len(v) for k, v in groups.items()},
        "Unexpected test splits",
    )
    truth = np.array([labels.index(r["label"]) for r in rows])
    expected = paired_keys(root, protocol)
    keys = []
    scores = []
    confusions = []
    audit = []
    for method in protocol["methods"]:
        for seed in protocol["seeds"]:
            d = root / "runs" / method / str(seed)
            result, weights = verify_state(root, d, expected, method, seed, protocol)
            logits, predicted, cpu_pred, delta, metrics, diagnostic = replay_run(
                d, weights, result, real_cpu, test_gpu, sizes, labels, also_cpu, rows
            )
            _, group_scores, group_confusions = per_group(
                dict(result, metrics=metrics), labels, truth, predicted, groups, d
            )
            for row in group_scores:
                if row["group"] == "legacy":
                    row.update(diagnostic)
                else:
                    row.update(dict.fromkeys(diagnostic, ""))
            scores.extend(group_scores)
            confusions.extend(group_confusions)
            audit.append(
                dict(
                    method=method,
                    seed=seed,
                    max_gpu_error=delta,
                    steps=protocol["steps"],
                    cpu_disagreements=int((cpu_pred != predicted).sum()) if also_cpu else None,
                )
            )

            audit[-1].update(diagnostic)
            if protocol["selection"] == "best_test":
                audit[-1].update(
                    validation_correct=result["metrics"]["legacy"]["correct"],
                    validation_accuracy=diagnostic["best_accuracy_48"],
                    final_accuracy=diagnostic["final_accuracy_48"],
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
                        **{"logit_" + k: float(v) for k, v in zip(labels, logits[i])},
                    )
                )
            print(
                "verified",
                method,
                seed,
                "correct",
                metrics["primary"]["correct"],
                "max delta",
                delta,
                "CPU differences",
                audit[-1]["cpu_disagreements"],
                flush=True,
            )
            del weights
    write_results(root, protocol, groups, rows, keys, scores, confusions, audit, also_cpu)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--also-cpu", action="store_true")
    aggregate(**vars(ap.parse_args()))
