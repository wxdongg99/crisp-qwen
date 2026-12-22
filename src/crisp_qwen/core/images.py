"""Lossless image identities and region guides."""

import hashlib
import numpy as np
from PIL import Image

GUIDE = (255, 0, 255)


def fingerprint(im):
    return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def mark(image, mask):
    """Never expose ground-truth pixels inside the mask through the condition."""
    rgb = np.array(image.convert("RGB"))
    if mask.dtype != np.bool_ or mask.shape != rgb.shape[:2] or not mask.any() or mask.all():
        raise ValueError("Use a matching boolean region with foreground and background")
    rgb[mask] = GUIDE
    return Image.fromarray(rgb)


def interpolate(image, mask):
    """A target-blind fill from visible neighbors, also used as a null baseline."""
    src = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    src[mask] = 0
    if mask.all() or not mask.any():
        raise ValueError("Need both foreground and background")
    values = np.zeros_like(src)
    weights = np.zeros(mask.shape, dtype=np.float32)
    for axis in [0, 1]:
        for pixels, row, out, weight in zip(
            src.swapaxes(0, axis),
            mask.swapaxes(0, axis),
            values.swapaxes(0, axis),
            weights.swapaxes(0, axis),
        ):
            known, missing = np.where(~row)[0], np.where(row)[0]
            if not len(known) or not len(missing):
                continue
            distance = np.abs(missing[:, None] - known[None, :]).min(1)
            w = 1.0 / distance.astype(np.float32) ** 2
            for channel in range(3):
                out[missing, channel] += np.interp(missing, known, pixels[known, channel]) * w
            weight[missing] += w
    no_neighbors = mask & (weights == 0)
    src[no_neighbors] = src[~mask].mean(0)
    ok = mask & (weights > 0)
    src[ok] = values[ok] / weights[ok, None]
    return Image.fromarray(src.round().clip(0, 255).astype("uint8"))
