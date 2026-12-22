"""Summarize paired 30/200 CRISP runs with frozen class mappings and independent checkpoint replays."""

import argparse
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.metrics import pixel_ap

SEEDS = (0, 1, 7, 19, 42)
BUDGET = {"cls": (30, 12500), "loc": (200, 500)}
METHODS = ("baseline", "qwen")
CATEGORIES = ("grid", "leather")
METRICS = ("accuracy", "auroc_i", "auroc_p", "ap_p", "pro")


def check_run(root, c, m, t, s):
    path = root / "results" / c / m / t / str(s)
    rec = read(path / "result.json")
    cfg = rec["run"]
    require([cfg[k] for k in ("category", "method", "task", "seed")] == [c, m, t, s], "Wrong run mapping")
    check = read(root / "checks" / f"replay-{t}-{c}-{m}-{s}.json")
    require(
        check["result_sha"] == digest(path / "result.json")
        and check["model_sha"] == rec["model_sha"] == digest(path / "best.pt")
        and rec["output_sha"] == digest(path / "selected.npy"),
        "Stale verification",
    )
    require(
        check["delta"].keys() == ({"accuracy"} if t == "cls" else set(METRICS[1:])),
        "Missing native replay scores",
    )
    require(rec["replay_max"] < 1e-6 and max(map(abs, check["delta"].values())) < 1e-6, "Changed replay")
    epochs, examples = BUDGET[t]
    history = rec["history"]
    require(
        len(history) == epochs == cfg["epochs"]
        and cfg["bs"] == 8
        and cfg["examples"] == examples
        and cfg["steps"] == epochs * math.ceil(examples / 8),
        "Wrong budget",
    )
    for i, r in enumerate(history):
        a = r["metrics"]
        score = a["accuracy"] if t == "cls" else sum(a[k] for k in METRICS[1:])
        lr = 1e-4 * 0.2 ** (int(i >= int(0.8 * epochs)) + int(i >= int(0.9 * epochs)))
        require(
            i + 1 == r["epoch"]
            and math.isclose(r["lr"], lr, abs_tol=1e-12)
            and score == r["selection"]
            and math.isfinite(r["train_loss"] + score),
            "Epoch mismatch",
        )
    win = max(history, key=lambda x: x["selection"])
    require(win == rec["winner"] and win["epoch"] == check["epoch"], "Wrong selection or tie handling")
    originals = read(root / "packed" / c / m / "index.json")
    require(originals["labels"] == cfg["classes"], "Class order changed")
    stored = root / "packed" / c / m / "index.json"
    if digest(stored) != cfg["source"]:
        # Earlier workers serialized NPY digests in local filesystem order. Accept
        # such a receipt only if its bytes and its full decoded content both match.
        proofs = root / "checks"
        candidates = list(proofs.glob(f"*/packed/{c}/{m}/index.json")) + list(
            proofs.glob(f"*-{c}-{m}.json")
        )
        require(
            any(digest(f) == cfg["source"] and read(f) == originals for f in candidates),
            "No equivalent source manifest for this worker",
        )
    return cfg, win, history[-1], np.load(path / "selected.npy", allow_pickle=False)


def checks(root, c):
    p = root / "packed" / c
    a, b = [read(p / m / "index.json") for m in METHODS]
    for m, meta in zip(METHODS, [a, b]):
        for name, h in meta["hashes"].items():
            require(digest(p / m / name) == h, "Changed input " + name)
    require(set(a) == set(b) and set(a["hashes"]) == set(b["hashes"]), "Mismatched input fields")
    require(
        {k for k in a if a[k] != b[k]} == {"hashes", "method"}
        and {k for k, v in a["hashes"].items() if b["hashes"].get(k) != v} == {"positives.npy"},
        "Unpaired inputs",
    )
    gt = np.load(p / "baseline/gt.npy", allow_pickle=False).astype(np.uint8)
    labels = np.load(p / "baseline/truth_cls.npy", allow_pickle=False)
    groups = np.array([Path(k).parent.name for k in a["test"]])
    require(
        len(gt) == len(groups) and (groups != "good").sum() == len(labels), "Inconsistent test counts"
    )
    return gt, groups, labels


def analyze(root):
    rows, classes, changes, history = [], [], [], []
    for c in CATEGORIES:
        gt, groups, labels = checks(root, c)
        for s in SEEDS:
            proof = {}
            correct = {}
            for m in METHODS:
                result = dict(category=c, method=m, seed=s)
                for t in ("cls", "loc"):
                    cfg, win, end, pred = check_run(root, c, m, t, s)
                    same = {k: v for k, v in cfg.items() if k not in ("method", "source", "device")}
                    require(
                        proof.setdefault(t, same) == same, "Paired initialization or schedule changed"
                    )
                    result[t + "_epoch"] = win["epoch"]
                    for metric in ("accuracy",) if t == "cls" else (*METRICS[1:], "ap_i"):
                        result[metric] = win["metrics"][metric]
                        result["last_" + metric] = end["metrics"][metric]
                    if t == "cls":
                        cls_pred = pred.argmax(1)
                        same_class = cls_pred == labels
                        correct[m] = same_class
                        result.update(correct=int(same_class.sum()), n=len(labels))
                        require(
                            win["metrics"]["predicted"] == cls_pred.tolist()
                            and same_class.mean() == result["accuracy"],
                            "Held-out labels changed",
                        )
                    else:
                        require(gt.shape == pred.shape and np.isfinite(pred).all(), "Prediction shape")
                        for i, k in enumerate(cfg["classes"]):
                            keep = (groups == "good") | (groups == k)
                            require((groups == k).sum() == (labels == i).sum() > 0, "Wrong defect panel")
                            classes.append(
                                dict(
                                    category=c,
                                    method=m,
                                    seed=s,
                                    defect=k,
                                    n=int((labels == i).sum()),
                                    correct=int(same_class[labels == i].sum()),
                                    recall=float(same_class[labels == i].mean()),
                                    ap_p=pixel_ap(gt[keep], pred[keep]),
                                )
                            )
                    for ep in read(root / "results" / c / m / t / str(s) / "result.json")["history"]:
                        history.append(
                            dict(
                                category=c,
                                method=m,
                                task=t,
                                seed=s,
                                epoch=ep["epoch"],
                                loss=ep["train_loss"],
                                selection=ep["selection"],
                                selected=int(ep["epoch"] == win["epoch"]),
                            )
                        )
                rows.append(result)
            left, right = rows[-2:]
            a, b = [correct[m] for m in METHODS]
            changes.append(
                dict(
                    category=c,
                    seed=s,
                    gained=int((~a & b).sum()),
                    lost=int((a & ~b).sum()),
                    net=int(b.sum() - a.sum()),
                    **{k + "_pp": 100 * (right[k] - left[k]) for k in METRICS},
                )
            )
    return rows, classes, changes, history


def summaries(rows):
    for c in (*CATEGORIES, "macro"):
        for m in METHODS:
            panel = [r for r in rows if r["method"] == m and (c == "macro" or r["category"] == c)]
            group = {}
            for key in (*METRICS, *("last_" + k for k in METRICS)):
                values = [100 * mean(x[key] for x in panel if x["seed"] == s) for s in SEEDS]
                group[key] = dict(mean=mean(values), sd=stdev(values), values=values)
            yield c, m, group


def evaluate(root, out):
    rows, classes, changes, history = analyze(root)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in zip(("seeds", "defects", "changes", "epochs"), (rows, classes, changes, history)):
        write_csv(out / f"{name}.csv", data)
    table = {category: {} for category in (*CATEGORIES, "macro")}
    for category, method, scores in summaries(rows):
        table[category][method] = scores
    atomic_json(out / "summary.json", table)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    with staged_dir(a.out) as stage:
        evaluate(a.root, stage)
