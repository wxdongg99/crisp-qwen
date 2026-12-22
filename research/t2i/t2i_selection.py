"""Score all paired mask attempts, using only the designated validation slice as the area reference."""

from statistics import mean
import math

import numpy as np
from crisp_qwen.core.io import require


def quality(rows, reference, near=0.8):
    from scipy.stats import wasserstein_distance

    require(
        rows and len(reference) > 0 and min(reference) > 0, "Need candidates and positive reference areas"
    )
    good = [r for r in rows if r["usable"]]
    a = [r["area_pct"] for r in rows]
    p10, med, p90 = map(float, np.percentile(a, [10, 50, 90]))
    w = float(wasserstein_distance(a, reference))
    seen = set()
    fresh = 0.0
    for r in good:
        if r["pixels"] not in seen and not r["exact"] and r["closest_iou"] < near:
            fresh += r["match"]
        seen.add(r["pixels"])
    return dict(
        n=len(rows),
        valid=len(good),
        valid_rate=len(good) / len(rows),
        duplicates=len(good) - len(seen),
        copies=sum(r["exact"] for r in good),
        area_p10=p10,
        area_p50=med,
        area_p90=p90,
        ref_p50=float(np.median(reference)),
        w1_pp=w,
        area_fit=1 / (1 + w / float(np.mean(reference))),
        shape=mean(r["match"] for r in rows),
        near=sum(r["closest_iou"] >= near for r in good),
        fresh=fresh / len(rows),
    )


def score(r, floor):
    """Fixed utility on [0, 1]. The validation floor belongs to the calibration sweep."""
    require(math.isfinite(r["val_loss"]) and 0 < floor <= r["val_loss"], "Invalid validation loss")
    return (
        0.4 * r["fresh"]
        + 0.20 * r["shape"]
        + 0.20 * r["area_fit"]
        + 0.15 * floor / r["val_loss"]
        + 0.05 * r["valid_rate"]
    )


def select(rows):
    """One defect only. Do not select on the confirmation seeds."""
    require(
        rows
        and len({r["group"] for r in rows}) == 1
        and len({r["step"] for r in rows}) == len(rows)
        and len({(r["seed"], r["n"]) for r in rows}) == 1,
        "Mismatched candidates",
    )
    floor = min(r["val_loss"] for r in rows)
    ranked = [dict(r, score=score(r, floor)) for r in rows]
    gate = min(0.95, max(r["valid_rate"] for r in ranked))
    eligible = [r for r in ranked if r["valid_rate"] >= gate]
    best = max(r["score"] for r in eligible)
    cutoff = best - 0.01 if gate >= 0.95 else best
    chosen = min((r for r in eligible if r["score"] >= cutoff), key=lambda r: r["step"])
    return chosen, ranked
