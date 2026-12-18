"""Paired CRISP geometry for the frozen Qwen feature cache."""

import hashlib
import random

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from zju_common import require
from zju_protocol import GRID, IMAGE_SIZE, SIZE, TRAIN

CRISP = "crisp"
LEGACY = "legacy"
MODES = (CRISP, LEGACY)
DEFAULT_PROBABILITY = 0.5


def augmentation_options(meta):
    """Propagate only signed fields. Unmarked caches keep their original run identities."""
    return {key: meta[key] for key in ("augmentation", "augment_probability") if key in meta}


def crisp_view(rgb, mask, view, seed, attempt=0):
    """View 0 is clean. Cache paired geometry, then choose clean/augmented per optimizer step."""
    require(rgb.shape == (*IMAGE_SIZE, 3) and mask.shape == IMAGE_SIZE, "Invalid image or mask size")
    require(mask.dtype == np.bool_ and mask.any() and not mask.all(), "Invalid source mask")
    if view == 0:
        return rgb, mask, dict(view=0, flip=[])

    rng = random.Random(f"crisp-v1/{seed}/{view}/{attempt}")
    side = 2 * SIZE
    # CRISP rotates in [-1, 1]. Its zero fill means mid-gray RGB and zero mask.
    image = torch.tensor(rgb, dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
    pair = torch.cat((image, torch.tensor(mask, dtype=torch.float32)[None]))
    pair = TF.resize(pair, [side, side], antialias=True)
    axes = [axis for axis in (0, 1) if rng.random() < 0.5]
    pair = pair.flip([axis + 1 for axis in axes])
    angle = rng.randint(0, 20)
    rotated = TF.rotate(pair, angle, interpolation=InterpolationMode.NEAREST)
    support = rotated[3] > 0.5
    # A corner defect can rotate completely off the canvas. Keep the flipped source then.
    if not support.any():
        rotated, angle = pair, 0
        support = rotated[3] > 0.5
    ys, xs = torch.where(support)
    top = rng.randint(0, int(ys.min()))
    left = rng.randint(0, int(xs.min()))
    # Python slices exclude the upper bound. Include the final positive pixel.
    bottom = rng.randint(int(ys.max()) + 1, side)
    right = rng.randint(int(xs.max()) + 1, side)
    crop = (left, top, right, bottom)
    resized = TF.resize(rotated[:, top:bottom, left:right], list(IMAGE_SIZE), antialias=True)
    region = (resized[3] > 0.5).numpy()
    pixels = ((resized[:3] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()
    return pixels, region, dict(view=view, flip=axes, angle=angle, crop=list(crop), attempt=attempt)


def crisp_plan(order, cycle, seed, probability=DEFAULT_PROBABILITY):
    """Reserve one clean slot per source and a private slot for every augmented visit."""
    require(
        type(probability) in (float, int) and 0 <= probability <= 1, "Invalid augmentation probability"
    )
    rng = random.Random(f"crisp-gate/{seed}")
    slots = [(src, 0) for src in range(TRAIN)]
    indices = []
    for step, original in enumerate(order, 1):
        source = original // cycle
        if rng.random() < probability:
            indices.append(len(slots))
            slots.append((source, step))
        else:
            indices.append(source)
    return slots, indices


def fresh_views(sources, slots, seed):
    """A transformed RGB must be unique, even after rounding back to uint8."""
    seen = set()
    for src, step in slots:
        rgb, mask, row = sources[src]
        for attempt in range(32):
            x, m, params = crisp_view(rgb, mask, step, seed, attempt)
            fingerprint = hashlib.sha256(x.tobytes()).digest()
            if m.any() and not m.all() and fingerprint not in seen:
                seen.add(fingerprint)
                yield x, m, dict(row, **params)
                break
        else:
            raise ValueError(f"Cannot produce a distinct view for {row['key']} at step {step}")


def protect_support(raw, lfp32, coverage, rows):
    """Recover only augmented masks which have no matching positive Qwen token."""
    from torch.nn import functional as F

    support = F.adaptive_max_pool2d(raw, GRID).flatten(1)
    missed = ((coverage > 0) & (support > 0)).any(dim=1).logical_not().nonzero().flatten()
    for i in missed.tolist():
        row = rows[i]
        require(row["split"] == "train" and row["view"] > 0, "LFP missed a clean or validation mask")
        recovered = F.adaptive_max_pool2d(raw[i], lfp32.shape[-2:])
        require(recovered.any() and not recovered.all(), "Invalid support fallback")
        lfp32[i] = recovered
        row["projection_fallback"] = "max_pool"
    return len(missed)
