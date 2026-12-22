"""Multi-seed pattern classification. Each worker requires one visible GPU."""

import argparse
import gc
import math
import time
from pathlib import Path

import numpy as np
import torch

from crisp_qwen.evaluation.common.checkpoint import Checkpoints
from crisp_qwen.evaluation.zju.panels import class_metrics, test_groups, winning_epoch
from crisp_qwen.evaluation.zju.engine import (
    BestEpoch,
    Classifier,
    check_input,
    model_hash,
    normalized,
    predict,
    pretrained,
)
from crisp_qwen.core.queue import add_worker_selection, run_queue
from crisp_qwen.core.io import atomic_json, atomic_target, read, require
from crisp_qwen.core.tensors import atomic_save, deterministic
from crisp_qwen.core.hashing import digest
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.data.zju.protocol import classifier_run, learning_rate
from crisp_qwen.core.records import identify


def evaluate(scores, rows):
    require(scores.shape == (len(rows), len(CLASSES)) and np.isfinite(scores).all(), "Invalid logits")
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    pred = scores.argmax(1)
    sections = test_groups(rows)
    result = {k: class_metrics(y[ids], pred[ids]) for k, ids in sections.items()}
    require(
        [rows[i]["key"] for i in sections["primary"]] == [rows[i]["key"] for i in sections["filled"]],
        "Misaligned control",
    )
    result["filled_same_prediction"] = int((pred[sections["primary"]] == pred[sections["filled"]]).sum())
    return result


def restore_history(cl, last, signature, selector=None):
    plan = cl.plan
    history = []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        require(
            state["signature"] == signature
            and len(state["history"]) <= plan["epochs"]
            and state["steps"] == len(state["history"]) * plan["steps_per_epoch"],
            last,
        )
        if selector is not None:
            selector.restore(state, last, state["steps"] == plan["steps"])
        cl.restore(state)
        history = state["history"]
        del state
    return history


def train_epochs(cl, last, signature, history, selector=None):
    plan = cl.plan
    method, seed = signature["method"], signature["seed"]
    checkpoints = Checkpoints(last, plan["save_every"])
    for epoch in range(len(history), plan["epochs"]):
        stats = run_epoch(cl, epoch)
        if selector is not None:
            selector.observe(cl.net, stats)
            print(
                "validation",
                method,
                seed,
                "epoch",
                epoch + 1,
                "correct",
                stats["validation_correct"],
                "/",
                len(selector.truth),
                "best",
                selector.correct,
                flush=True,
            )
        history.append(stats)
        count = stats["steps"]
        if epoch == 0 or checkpoints.due(epoch + 1, plan["epochs"]):
            selection = (
                selector.checkpoint(last, epoch + 1 == plan["epochs"]) if selector is not None else {}
            )
            checkpoints.save(
                dict(
                    signature=signature,
                    net=cl.net.state_dict(),
                    opt=cl.opt.state_dict(),
                    steps=count,
                    history=history,
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    **selection,
                )
            )
        print(
            "epoch",
            method,
            seed,
            epoch + 1,
            "steps",
            count,
            "lr",
            stats["lr"],
            "train_loss",
            round(stats["loss"], 6),
            "train_acc",
            round(stats["train_acc"], 5),
            "seconds",
            round(history[-1]["seconds"], 2),
            flush=True,
        )
    require(
        len(history) == plan["epochs"]
        and history[-1]["steps"] == plan["steps"]
        and all(r["lr"] == learning_rate(plan, i) for i, r in enumerate(history)),
        last,
    )
    cl.check_steps(plan["steps"])


def run_epoch(cl, epoch):
    plan = cl.plan
    start = time.monotonic()
    lr = cl.set_epoch(epoch)
    require(math.isclose(float(cl.lr), lr, rel_tol=1e-6), "Learning rate not applied")
    stats = torch.stack([cl.step(ids) for ids in cl.order[epoch].unbind()]).cpu().numpy()
    require(
        stats.shape == (plan["steps_per_epoch"], 2) and np.isfinite(stats).all(),
        f"Invalid classifier statistics in epoch {epoch + 1}",
    )
    count = (epoch + 1) * plan["steps_per_epoch"]
    cl.check_steps(count)
    loss, acc = stats.mean(axis=0, dtype=np.float64)
    return dict(
        epoch=epoch + 1,
        steps=count,
        lr=lr,
        loss=float(loss),
        train_acc=float(acc),
        seconds=time.monotonic() - start,
    )


def train(root, weights, seed, method, use_graph):
    plan = classifier_run(root)
    require(method in plan["methods"] and seed in plan["seeds"], "Unknown method or seed")
    dest = root / "runs" / method / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    data = check_input(root, method + ".npy")
    images = normalized(np.load(data, allow_pickle=False))
    require(images.shape == (plan["input_rows"], SIZE, SIZE, 3), method)
    cl = Classifier(images, plan, weights, seed, use_graph)
    if (root / "legacy_check.json").exists():
        require(
            cl.initial == read(root / "legacy_check.json")[str(seed)], "Historical initialization changed"
        )
    signature = dict(
        method=method,
        seed=seed,
        init=cl.initial,
        schedule=cl.schedule_sha,
        input_manifest=digest(root / "inputs/manifest.json"),
        protocol=digest(root / "protocol.json"),
        graph=use_graph,
        torch_version=str(torch.__version__),
        deterministic=True,
    )
    identify(dest, "classification", signature)
    last = dest / "last.pt"
    rows = read(check_input(root, "test_rows.json"))
    test = normalized(np.load(check_input(root, "test.npy"), allow_pickle=False))
    selector = BestEpoch(test, rows) if plan["selection"] == "best_test" else None
    history = restore_history(cl, last, signature, selector)
    print(
        "start",
        method,
        seed,
        "completed epochs",
        len(history),
        cl.initial[:12],
        cl.schedule_sha[:12],
        flush=True,
    )
    train_epochs(cl, last, signature, history, selector)
    export_classifier(cl.net, dest, history, selector, test, rows, signature)


def export_classifier(net, dest, history, selector, test, rows, signature):
    final = dest / "final.pt"
    atomic_save(net.state_dict(), final)
    extra = {}
    if selector is not None:
        winner = winning_epoch(history, selector.truth)
        final_scores = predict(net, test, rows)
        final_logits = dest / "final_logits.npy"
        save_logits(final_logits, final_scores)
        extra.update(
            selection="best_test",
            selection_group="legacy",
            selected_epoch=winner["epoch"],
            best_sha=digest(dest / "best.pt"),
            final_logits_sha=digest(final_logits),
            final_metrics=evaluate(final_scores, rows),
        )
        net.load_state_dict(selector.weights, strict=True)
    scores = predict(net, test, rows)
    results = evaluate(scores, rows)
    if selector is not None:
        require(
            scores[: len(selector.truth)].argmax(1).tolist() == winner["validation_predictions"],
            "Selected epoch did not replay",
        )
    save_logits(dest / "logits.npy", scores)
    receipt = dict(
        **extra,
        **signature,
        train=history,
        metrics=results,
        state_sha=digest(dest / "last.pt"),
        final_sha=digest(final),
        model_state_hash=model_hash(net),
        logits_sha=digest(dest / "logits.npy"),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    atomic_json(dest / "result.json", receipt)
    print(
        "DONE",
        signature["method"],
        signature["seed"],
        {name: results[name]["correct"] for name in test_groups(rows)},
        flush=True,
    )


def save_logits(path, scores):
    with atomic_target(path) as tmp, tmp.open("wb") as f:
        np.save(f, scores, allow_pickle=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    add_worker_selection(ap)
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    deterministic()
    require(torch.cuda.device_count() == 1, "Exactly one GPU must be visible")
    cfg = classifier_run(a.root)
    weights = pretrained(a.root, a.weights)
    methods = cfg["methods"]
    queue = []
    for j, seed in enumerate(cfg["seeds"]):
        shift = j % len(methods)
        queue.extend((m, seed) for m in methods[shift:] + methods[:shift])

    def worker(method, seed):
        done = a.root / "runs" / method / str(seed) / "result.json"
        if done.exists():
            z = read(done)
            if cfg["selection"] == "best_test":
                require(
                    z.get("selection") == "best_test"
                    and z["best_sha"] == digest(done.parent / "best.pt")
                    and z["final_logits_sha"] == digest(done.parent / "final_logits.npy"),
                    done,
                )
            require(
                z["protocol"] == digest(a.root / "protocol.json")
                and z["input_manifest"] == digest(a.root / "inputs/manifest.json")
                and z["logits_sha"] == digest(done.parent / "logits.npy")
                and z["final_sha"] == digest(done.parent / "final.pt"),
                done,
            )
            return
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            torch.cuda.reset_peak_memory_stats()
            train(a.root, weights, seed, method, not a.eager)
        stream.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

    run_queue(queue, a.worker, a.root / "locks", lambda m, s: f"{m}-{s}", worker, seed=a.seed)


if __name__ == "__main__":
    main()
