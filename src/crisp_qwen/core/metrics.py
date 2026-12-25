"""Shared metrics and names."""


def pixel_ap(gt, scores):
    import numpy as np

    # Cumulative precision at the end of each tied score block, weighted by recall gain.
    order = np.argsort(scores.ravel())[::-1]
    sorted_scores = scores.ravel()[order]
    end = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    positives = gt.ravel()[order].cumsum()[end]
    return float(np.sum(np.diff(positives, prepend=0) * (positives / (end + 1))) / positives[-1])


METRICS = ("auroc_i", "ap_i", "auroc_p", "ap_p", "pro")

CLASSIFICATION_WINDOW = range(21, 31)
PRIMARY_CLASSIFICATION = f"macro_recall_{CLASSIFICATION_WINDOW.start}_{CLASSIFICATION_WINDOW[-1]}"
