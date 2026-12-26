"""Blind counterfactual guide construction for few-shot defect editing.

The restorer sees one *wide* hole. Every construction below leaves the real
RGB training target untouched. The result is painted with the original narrow
mark only after applying paired geometry. Reconstruction draws are exchangeable,
not consecutive video frames.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from crisp_qwen.core.io import require


def distance(mask):
    require(mask.ndim == 2 and mask.dtype == np.bool_ and mask.any() and not mask.all(), "Binary defect")
    return distance_transform_edt(~mask).astype(np.float32)


def smooth(z, sd):
    return gaussian_filter(z, [0.0] * (z.ndim - 3) + [sd, sd, 0.0], mode="reflect", truncate=3.0)


def bands(x):
    """A telescoping decomposition of an RGB image, coarse to fine."""
    fine = smooth(x, 0.9)
    coarse = smooth(x, 3.0)
    return np.stack((coarse, fine - coarse, x - fine))


def quantize(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def feather(photo, mask, proposals, radius):
    """Blend only the outer rim of an expanded repair. Inside the core the source is never copied."""
    require(radius > 6, "Expanded blind region required")
    a = np.clip((radius - distance(mask)) / 6, 0.0, 1.0)[..., None]
    return quantize(a * proposals + (1 - a) * photo)


@dataclass(frozen=True)
class Evidence:
    hidden: np.ndarray
    changes: np.ndarray
    ratio: np.ndarray
    ring: np.ndarray
    core: np.ndarray


def evidence(photo, mask, repairs, radius):
    require(photo.shape == mask.shape + (3,) and photo.dtype == np.uint8, "Need one RGB training photo")
    require(
        repairs.shape == (4,) + photo.shape and repairs.dtype == np.uint8, "Need four registered repairs"
    )
    require(radius > 6, "Missing expanded region")
    d = distance(mask)
    ring = (d > 0) & (d <= radius)
    require(ring.any(), "No exterior available")
    require(np.all(photo[d > radius] == repairs[:, d > radius]), "Repairs changed the trusted exterior")
    # Hide the core before filtering. Otherwise a spatial filter moves the defect into the guide.
    hidden = photo.astype(np.float32)
    hidden[mask] = np.median(repairs[:, mask], axis=0)
    diff = repairs.astype(np.float32) - hidden
    changes = bands(diff)
    centre = np.median(changes, axis=1)
    signal = smooth(np.mean(centre**2, axis=-1, keepdims=True), 1.5)[..., 0]
    scatter = np.mean((changes - centre[:, None]) ** 2, axis=(1, 4))
    ratio = signal / (smooth(scatter[..., None], 1.5)[..., 0] + 4.0)
    return Evidence(hidden, changes, ratio, ring, mask)


def calibrate(normals, quantile=0.9):
    """One product, independent normal training photos. Equal weight per footprint."""
    require(0 < quantile < 1, "Invalid calibration quantile")
    levels = [np.quantile(e.ratio[:, e.ring], quantile, axis=1) for e in normals]
    require(len(levels) > 0 and np.isfinite(levels).all(), "Missing calibration data")
    return np.maximum(np.median(levels, axis=0), 1.0e-4).astype(np.float32)


def confidence(e, levels):
    require(
        levels.shape == (3,) and np.isfinite(levels).all() and (levels > 0).all(), "Calibration missing"
    )
    return np.maximum(1 - levels[:, None, None] / np.maximum(e.ratio, 1.0e-8), 0) * e.ring


def restore(e, levels, *, policy="adaptive", seed=0):
    """Return four RGB candidates, blind to the target core. Do not replace training targets."""
    gate = confidence(e, levels)
    if policy == "shuffled":
        # Same three gains at each sampled position, same histogram, lost correspondence.
        index = np.random.default_rng(seed).permutation(int(e.ring.sum()))
        gate[:, e.ring] = gate[:, e.ring][:, index]
    elif policy == "coarse":
        gate[1:] = 0
    elif policy == "common":
        gate[:] = gate.mean(0)
    elif policy != "adaptive":
        raise ValueError(f"Unknown guide policy {policy}")
    # The core is ultimately covered with magenta. Replace it blind even in intermediate files.
    gate[:, e.core] = 1.0
    return quantize(e.hidden + (gate[:, None, :, :, None] * e.changes).sum(0))
