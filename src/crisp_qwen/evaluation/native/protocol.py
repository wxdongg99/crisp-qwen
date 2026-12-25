"""Selection and pairing invariants of new_crisp's downstream experiments."""

import math
from crisp_qwen.core.io import require
from crisp_qwen.core.metrics import CLASSIFICATION_WINDOW

EPOCHS = {"cls": 30, "loc": 200}
SEEDS = [0, 1, 7, 19, 42]


def classification_window(history, truth, classes):
    """Fixed epoch mean of macro recall, in [0,1]. Do not pool predictions or pick a winner."""
    import numpy as np

    labels = np.asarray(truth)
    require(
        labels.ndim == 1
        and labels.dtype.kind in "iu"
        and classes >= 2
        and np.array_equal(np.unique(labels), np.arange(classes)),
        "Missing or invalid class labels",
    )
    require(
        [row["epoch"] for row in history] == list(range(1, len(history) + 1))
        and len(history) >= CLASSIFICATION_WINDOW[-1],
        "Incomplete classification window",
    )
    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels, minlength=classes)
    values = []
    for epoch in CLASSIFICATION_WINDOW:
        scores = history[epoch - 1]["metrics"]
        pred = np.asarray(scores["predicted"])
        require(
            pred.shape == labels.shape
            and pred.dtype.kind in "iu"
            and ((0 <= pred) & (pred < classes)).all(),
            "Invalid epoch predictions",
        )
        hits = pred == labels
        require(
            scores["n"] == labels.size
            and scores["correct"] == int(hits.sum())
            and scores["accuracy"] == float(hits.mean()),
            "Inconsistent epoch scores",
        )
        values.append(float(np.mean(np.bincount(labels[hits], minlength=classes) / counts)))
    return math.fsum(values) / len(values)


def classification_scores(predicted, truth):
    correct = predicted == truth
    n = len(correct)
    require(n and predicted.shape == truth.shape, "Wrong classification panel")
    last = n % 100 or 100
    return dict(
        correct=int(correct.sum()),
        n=n,
        accuracy=float(correct.mean()),
        last_batch=float(correct[-last:].mean()),
        predicted=predicted.tolist(),
    )


def selection(task, metrics):
    # The native classifier returns the last batch. All reported Top-1s use the full cohort.
    keys = ("last_batch",) if task == "cls" else ("auroc_i", "auroc_p", "ap_p", "pro")
    require(
        task in EPOCHS and all(math.isfinite(metrics[k]) and 0 <= metrics[k] <= 1 for k in keys),
        "Invalid selection metrics",
    )
    return sum(metrics[k] for k in keys)


def check_pair(left, right):
    """Only the positives and the arm identity may differ within one paired comparison."""

    def common(cfg):
        return {k: v for k, v in cfg.items() if k not in ("source", "method")}

    require(
        left["method"] != right["method"] and common(left) == common(right),
        "Unpaired training: initialization, schedule, conditions, test data or runtime differ",
    )
