"""Selection and pairing invariants of new_crisp's downstream experiments."""

import math
from zju_common import require

EPOCHS = {"cls": 30, "loc": 200}
SEEDS = [0, 1, 7, 19, 42]
METRICS = ("auroc_i", "ap_i", "auroc_p", "ap_p", "pro")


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
