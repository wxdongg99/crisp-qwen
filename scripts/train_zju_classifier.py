"""Fixed-final 5-seed pattern classification. Each worker requires one visible GPU."""

import argparse
import fcntl
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from zju_full_bank import require, read
from zju_full_detector import deterministic, atomic_save
from zju_maskbank import digest
from zju_classification import test_groups, class_metrics, learning_rate
from zju_cls_engine import Classifier, check_input, pretrained, normalized, model_hash


@torch.no_grad()
def predict(net, images):
    net.eval()
    # Keep the former 48-image split in its own batch for the secondary endpoint.
    return torch.cat([net(v.permute(0, 3, 1, 2)) for v in images.split([48, 36, 36])]).cpu().numpy()


def evaluate(scores, rows):
    require(scores.shape == (120, 4) and np.isfinite(scores).all(), "Invalid logits")
    classes = ["pattern16", "pattern17", "pattern18", "pattern19"]
    y = np.array([classes.index(r["label"]) for r in rows])
    pred = scores.argmax(1)
    sections = test_groups(rows)
    result = {k: class_metrics(y[ids], pred[ids]) for k, ids in sections.items()}
    require(
        [rows[i]["key"] for i in sections["primary"]] == [rows[i]["key"] for i in sections["filled"]],
        "Misaligned control",
    )
    result["filled_same_prediction"] = int((pred[sections["primary"]] == pred[sections["filled"]]).sum())
    return result


def train(root, weights, seed, method, use_graph):
    plan = read(root / "protocol.json")
    require(
        plan["selection"].startswith("final only") and plan["repeat"] == 5 and plan["steps"] == 50000,
        "Incorrect classification protocol",
    )
    dest = root / "runs" / method / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    data = check_input(root, method + ".npy")
    images = normalized(np.load(data, allow_pickle=False))
    require(images.shape == (2000, 256, 256, 3), method)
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
    last = dest / "last.pt"
    history = []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        require(
            state["signature"] == signature
            and state["steps"] == len(state["history"]) * plan["steps_per_epoch"],
            last,
        )
        cl.restore(state)
        history = state["history"]
        del state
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
    for epoch in range(len(history), plan["epochs"]):
        start = time.monotonic()
        lr = cl.set_epoch(epoch)
        require(math.isclose(float(cl.lr), lr, rel_tol=1e-6), "Learning rate not applied")
        stats = torch.stack([cl.step(ids) for ids in cl.order[epoch].unbind()]).cpu().numpy()
        require(stats.shape == (1250, 2) and np.isfinite(stats).all(), f"Failed at {method} {seed} {epoch}")
        count = (epoch + 1) * 1250
        cl.check_steps(count)
        loss, acc = stats.mean(axis=0, dtype=np.float64)
        history.append(
            dict(
                epoch=epoch + 1,
                steps=count,
                lr=lr,
                loss=float(loss),
                train_acc=float(acc),
                seconds=time.monotonic() - start,
            )
        )
        if (epoch + 1) % 5 == 0 or epoch == 0:
            atomic_save(
                dict(
                    signature=signature,
                    net=cl.net.state_dict(),
                    opt=cl.opt.state_dict(),
                    steps=count,
                    history=history,
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                ),
                last,
            )
        print(
            "epoch",
            method,
            seed,
            epoch + 1,
            "steps",
            count,
            "lr",
            lr,
            "train_loss",
            round(loss, 6),
            "train_acc",
            round(acc, 5),
            "seconds",
            round(history[-1]["seconds"], 2),
            flush=True,
        )
    require(
        len(history) == 40
        and history[-1]["steps"] == 50000
        and all(r["lr"] == learning_rate(plan, i) for i, r in enumerate(history)),
        last,
    )
    cl.check_steps(50000)
    final = dest / "final.pt"
    atomic_save(cl.net.state_dict(), final)
    rows = read(check_input(root, "test_rows.json"))
    test = normalized(np.load(check_input(root, "test.npy"), allow_pickle=False))
    scores = predict(cl.net, test)
    np.save(dest / "logits.npy", scores)
    results = evaluate(scores, rows)
    receipt = dict(
        **signature,
        train=history,
        metrics=results,
        state_sha=digest(last),
        final_sha=digest(final),
        model_state_hash=model_hash(cl.net),
        logits_sha=digest(dest / "logits.npy"),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    tmp = dest / "result.tmp"
    tmp.write_text(json.dumps(receipt, indent=2))
    tmp.replace(dest / "result.json")
    print("DONE", method, seed, {name: results[name]["correct"] for name in test_groups(rows)}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--worker", type=int, choices=(0, 1), required=True)
    ap.add_argument("--eager", action="store_true")
    a = ap.parse_args()
    deterministic()
    require(torch.cuda.device_count() == 1, "Exactly one GPU must be visible")
    cfg = read(a.root / "protocol.json")
    weights = pretrained(a.root, a.weights)
    methods = cfg["methods"]
    queue = []
    for j, seed in enumerate(cfg["seeds"]):
        shift = j % len(methods)
        queue.extend((m, seed) for m in methods[shift:] + methods[:shift])
    primary = queue[a.worker :: 2]
    spare = queue[1 - a.worker :: 2]
    locks = a.root / "locks"
    locks.mkdir(exist_ok=True)
    for method, seed in primary + spare:
        with (locks / f"{method}-{seed}").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            done = a.root / "runs" / method / str(seed) / "result.json"
            if done.exists():
                z = read(done)
                require(
                    z["protocol"] == digest(a.root / "protocol.json")
                    and z["input_manifest"] == digest(a.root / "inputs/manifest.json")
                    and z["logits_sha"] == digest(done.parent / "logits.npy")
                    and z["final_sha"] == digest(done.parent / "final.pt"),
                    done,
                )
                continue
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                torch.cuda.reset_peak_memory_stats()
                train(a.root, weights, seed, method, not a.eager)
            stream.synchronize()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
