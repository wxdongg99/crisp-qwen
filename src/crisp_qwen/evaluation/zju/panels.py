"""ZJU classification cohorts, label order, sampling and evaluation metrics."""

from collections import Counter

import numpy as np
from PIL import Image

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require
from crisp_qwen.core.images import fingerprint, interpolate
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT, VALIDATION
from crisp_qwen.core.geometry import IMAGE_SIZE
from crisp_qwen.data.spec import REAL_IDS, SPLITS


def class_order(n, repeat, batch_size, epochs):
    """Reproduce a shuffled DataLoader of repeated examples with no random transforms."""
    require(n * repeat % batch_size == 0, "Batch must divide the repeated dataset")
    import torch

    loader = torch.utils.data.DataLoader(
        range(n * repeat), batch_size=n * repeat, shuffle=True, num_workers=0
    )
    return torch.stack([next(iter(loader)) % n for _ in range(epochs)]).view(epochs, -1, batch_size)


def test_groups(rows):
    return {
        name: [i for i, r in enumerate(rows) if r["split"] in splits]
        for name, splits in [
            ("primary", ("holdout",)),
            ("legacy", ("holdout", "val")),
            ("normal", ("normal",)),
            ("filled", ("filled",)),
        ]
    }


def class_metrics(labels, predictions):
    target = np.asarray(labels, dtype=int)
    pred = np.asarray(predictions, dtype=int)
    require(target.shape == pred.shape and target.ndim == 1 and len(target) > 0, "Incorrect inputs")
    n = len(CLASSES)
    require(((target >= 0) & (target < n) & (pred >= 0) & (pred < n)).all(), "Invalid label")
    cm = np.bincount(target * n + pred, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    counts = cm.sum(1)
    recall = tp / counts.clip(min=1)
    f1 = 2 * tp / (counts + cm.sum(0)).clip(min=1)
    return dict(
        n=int(cm.sum()),
        correct=int(tp.sum()),
        accuracy=float(tp.sum() / cm.sum()),
        macro_f1=float(f1.mean()),
        recall=recall.tolist(),
        confusion=cm.tolist(),
    )


def read_rgb(path, expected=None):
    with Image.open(path) as im:
        require(im.size == IMAGE_SIZE, path)
        x = im.convert("RGB")
    if expected is not None:
        require(fingerprint(x) == expected, path)
    return x


def real_data(pilot):
    manifest = read(pilot / "data/manifest.json")
    expected = REAL_IDS
    require(
        len(manifest) == len(expected) and {m["key"]: m["split"] for m in manifest} == expected,
        "Changed real IDs",
    )
    records = []
    images = []

    def append(key, label, split, rgb):
        records.append(dict(key=key, label=label, split=split, sha=fingerprint(rgb)))
        images.append(np.asarray(rgb))

    for m in manifest:
        key = m["key"]
        d = pilot / "data/pairs" / key
        require(key.startswith(m["label"] + "_"), key)
        target = read_rgb(d / "target.png", m["rgb_sha256"])
        if m["split"] != "train":
            append(key, m["label"], m["split"], target)
    for m in read(pilot / "probe/test_normal.json"):
        require(m["origin"] == "normal/test", m)
        append(
            m["base_id"],
            m["label"],
            "normal",
            read_rgb(pilot / "probe/test_normal" / (m["base_id"] + ".png"), m["base_sha256"]),
        )
    for m in manifest:
        if m["split"] != "holdout":
            continue
        d = pilot / "data/pairs" / m["key"]
        target = read_rgb(d / "target.png", m["rgb_sha256"])
        region = np.asarray(Image.open(d / "mask.png").convert("L")) > 0
        filled = interpolate(target, region)
        require(fingerprint(filled) == fingerprint(read_rgb(d / "proxy.png")), d)
        append(m["key"], m["label"], "filled", filled)
    require(len({m["rgb_sha256"] for m in manifest}) == len(expected), "Duplicate real image")
    require(
        len(records) == len({r["sha"] for r in records}) == VALIDATION + 3 * HOLDOUT,
        "Unexpected test set",
    )
    for name, idx in test_groups(records).items():
        require(
            Counter(records[i]["label"] for i in idx)
            == {
                k: len(SPLITS["holdout"]) + (len(SPLITS["val"]) if name == "legacy" else 0)
                for k in CLASSES
            },
            name,
        )
    return records, np.stack(images)


def test_batches(rows):
    """Keep the legacy images together to reproduce historical batched inference."""
    groups = test_groups(rows)
    parts = [groups[k] for k in ("legacy", "normal", "filled")]
    require(all(parts) and sum(parts, []) == list(range(len(rows))), "Unexpected evaluation order")
    return [len(p) for p in parts]


def method_scale(method, renders):
    if method == "base":
        return next(iter(renders))
    if method in renders:
        return method
    prefix, _, scale = method.partition("-")
    require(prefix == "cfg" and scale in renders, f"Unavailable rendering: {method}")
    return scale


def selection_labels(rows):
    """Real defects only, in exactly the same order and batch used for replay."""
    n = test_batches(rows)[0]
    require(
        n == HOLDOUT + VALIDATION
        and {r["key"]: r["split"] for r in rows[:n]}
        == {k: v for k, v in REAL_IDS.items() if v != "train"}
        and all(r["key"].startswith(r["label"] + "_") for r in rows[:n]),
        "Expected all non-training defects for checkpoint selection",
    )
    return [CLASSES.index(r["label"]) for r in rows[:n]]


def winning_epoch(history, truth):
    """Recompute Top-1 from saved predictions. Strict improvement preserves the first tie."""
    require(history and len(truth) > 0, "Missing validation history")
    for epoch, row in enumerate(history, 1):
        pred = row["validation_predictions"]
        require(
            len(pred) == len(truth) and all(type(p) is int and 0 <= p < len(CLASSES) for p in pred),
            "Invalid validation predictions",
        )
        count = sum(p == y for p, y in zip(pred, truth))
        require(
            row["epoch"] == epoch
            and row["validation_correct"] == count
            and row["validation_accuracy"] == count / len(truth),
            "Validation history mismatch",
        )
    return max(history, key=lambda row: row["validation_correct"])


def final_outputs(folder, result, rows):
    """Recompute both denominators from the final logits, even for legacy best_test runs."""
    tracked = result.get("selection", "final") == "best_test"
    filename = "final_logits" if tracked else "logits"
    path = folder / (filename + ".npy")
    require(digest(path) == result[filename + "_sha"], path)
    logits = np.load(path, allow_pickle=False)
    require(logits.shape == (len(rows), len(CLASSES)) and np.isfinite(logits).all(), path)
    pred = logits.argmax(1)
    truth = np.array(selection_labels(rows))
    groups = test_groups(rows)
    source = result["final_metrics"] if tracked else result["metrics"]
    for group, expected in (("primary", HOLDOUT), ("legacy", HOLDOUT + VALIDATION)):
        ids = groups[group]
        require(
            len(ids) == expected and class_metrics(truth[ids], pred[ids]) == source[group],
            f"Final {group} metrics changed",
        )
    final = source["legacy"]["accuracy"]
    comparison = dict(final_accuracy_48=final)
    if tracked:
        winner = winning_epoch(result["train"], truth.tolist())
        require(
            result["selection_group"] == "legacy"
            and result["selected_epoch"] == winner["epoch"]
            and result["metrics"]["legacy"]["accuracy"] == winner["validation_accuracy"]
            and result["train"][-1]["validation_predictions"] == pred[: len(truth)].tolist()
            and result["best_sha"] == digest(folder / "best.pt"),
            "Stale classifier selection",
        )
        best = winner["validation_accuracy"]
        comparison.update(
            selected_epoch=winner["epoch"], best_accuracy_48=best, best_minus_final=best - final
        )
    return source, comparison, pred


def final_results(folder, result, rows):
    source, comparison, _ = final_outputs(folder, result, rows)
    return source, comparison
