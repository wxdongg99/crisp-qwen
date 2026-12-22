"""Read image pixels and measure edits independently of any training CLI."""

import numpy as np
from PIL import Image

from crisp_qwen.core.io import require
from crisp_qwen.core.geometry import SIZE


def pixels(p):
    with Image.open(p) as im:
        rgba = np.asarray(im.convert("RGBA")).astype("float32")
    require(rgba.shape == (SIZE, SIZE, 4), "Incorrect image dimensions")
    return rgba[:, :, :3], rgba[:, :, 3]


def diagnostics(image, alpha, src, mask, target=None):
    from scipy.ndimage import maximum_filter
    from sklearn.metrics import average_precision_score

    def gray(x):
        return x.mean(2)

    diff = np.abs(gray(image) - gray(src))
    far = maximum_filter(mask, 17) == 0
    inner = float(diff[mask].mean())
    outer = float(diff[~mask].mean())
    result = dict(
        area=float(mask.mean()),
        inside=inner,
        outside=outer,
        far=float(diff[far].mean()),
        gain=inner - outer,
        edit_ap=float(average_precision_score(mask.ravel(), diff.ravel())),
        tint=float((image.max(2) - image.min(2))[mask].mean()),
        pink_fraction=float(
            (((image[:, :, 0] - image[:, :, 1]) > 25) & ((image[:, :, 2] - image[:, :, 1]) > 25))[
                mask
            ].mean()
        ),
        alpha_min=float(alpha.min()),
    )
    if target is not None:
        result["target_mae"] = float(np.abs(gray(image) - gray(target))[mask].mean())
        result["null_mae"] = float(np.abs(gray(src) - gray(target))[mask].mean())
    return result
