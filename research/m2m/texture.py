"""Post-decoding ablations for normal images with a paired VAE reconstruction.

The reference error is observed on a defect-free image; actual editing drift is
not assumed equal to it. Fit only away from the mark and never touch a marked pixel.
"""

import numpy as np

from crisp_qwen.core.io import require
from research.m2m.references import bands, distance, quantize


def slopes(delta, error, *, robust=True):
    """Ridge slopes without intercept. Input rows are bands, columns are trusted pixel channels."""
    require(delta.shape == error.shape and delta.ndim == 2, "Pair reference and generated errors")
    if not delta.size:
        return np.zeros(len(delta), dtype=np.float32)

    def fit(weight):
        return (weight * error * delta).sum(1) / ((weight * error**2).sum(1) + delta.shape[1])

    a = fit(1.0)
    if robust:
        residual = np.abs(delta - a[:, None] * error)
        scale = np.median(residual, axis=1, keepdims=True) / 0.67449
        a = fit(np.minimum(1.0, 1.5 * (scale + 1.0) / np.maximum(residual, 1.0e-6)))
    return a.clip(0, 1)


def correct(image, base, mask, reconstruction, policy="multiscale", *, margin=16, transition=6):
    """Use the VAE self-error as a regressor. Returns a separate uint8 photo and fitted slopes."""
    require(image.shape == base.shape == reconstruction.shape == (*mask.shape, 3), "Paired RGB expected")
    require(all(x.dtype == np.uint8 for x in (image, base, reconstruction)), "Expected decoded RGB bytes")
    require(0 < transition <= margin, "Invalid texture fitting region")
    d = distance(mask)
    outside = d > margin
    y = image.astype(np.float32)
    drift, error = y - base, reconstruction.astype(np.float32) - base
    if policy == "unit":
        a, residual = np.ones(1, dtype=np.float32), error
    elif policy == "scalar":
        a = slopes(drift[outside].reshape(1, -1), error[outside].reshape(1, -1))
        residual = a[0] * error
    elif policy in ("multiscale", "shifted", "ordinary"):
        if policy == "shifted":
            error = np.roll(error, (len(error) // 2, error.shape[1] // 2), axis=(0, 1))
        u, v = bands(drift), bands(error)
        a = slopes(
            u[:, outside].reshape(3, -1), v[:, outside].reshape(3, -1), robust=policy != "ordinary"
        )
        residual = (v * a[:, None, None, None]).sum(0)
    else:
        raise ValueError(f"Unknown texture policy {policy}")
    corrected = quantize(y - np.minimum(1.0, d / transition)[..., None] * residual)
    return corrected, a
