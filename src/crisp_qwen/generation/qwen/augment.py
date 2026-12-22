"""Paired CRISP geometry for the frozen Qwen feature cache."""

import hashlib
import math
import random

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from crisp_qwen.core.io import require
from crisp_qwen.core.images import interpolate
from crisp_qwen.core.geometry import GRID, IMAGE_SIZE, SIZE
from crisp_qwen.data.zju.cohort_ids import TRAIN

CRISP = "crisp"
LEGACY = "legacy"
CRISP_V2 = "crisp-v2"
DYNAMIC = (CRISP, CRISP_V2)
MODES = (*DYNAMIC, LEGACY)
DEFAULT_PROBABILITY = 0.5


def augmentation_options(meta, probability=None):
    """Propagate only signed fields. Unmarked caches keep their original run identities."""
    opts = {key: meta[key] for key in ("augmentation", "augment_probability") if key in meta}
    if probability is not None and probability != opts.get("augment_probability"):
        require(
            opts.get("augmentation") == CRISP_V2
            and type(probability) in (int, float)
            and 0 <= probability <= opts["augment_probability"],
            "Training probability exceeds the prepared crisp-v2 cache or is invalid",
        )
        opts["augment_probability"] = probability
    return opts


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


def crisp_plan(order, cycle, seed, probability=DEFAULT_PROBABILITY, *, sources=TRAIN):
    """Reserve one clean slot per source and a private slot for every augmented visit."""
    require(
        type(probability) in (float, int) and 0 <= probability <= 1, "Invalid augmentation probability"
    )
    rng = random.Random(f"crisp-gate/{seed}")
    slots = [(src, 0) for src in range(sources)]
    indices = []
    for step, original in enumerate(order, 1):
        source = original // cycle
        if rng.random() < probability:
            indices.append(len(slots))
            slots.append((source, step))
        else:
            indices.append(source)
    return slots, indices


class DefectTransform:
    """One prepared source. Rotate, flip and zoom its image and mask in a single affine warp."""

    def __init__(self, rgb, mask):
        require(rgb.shape == (*IMAGE_SIZE, 3) and rgb.dtype == np.uint8, "Expected byte RGB")
        require(
            mask.shape == IMAGE_SIZE and mask.dtype == np.bool_ and mask.any() and not mask.all(),
            "Invalid mask",
        )
        self.foreground = rgb[mask]
        # Reflections must not duplicate a labelled defect outside the annotation.
        clean = np.asarray(interpolate(Image.fromarray(rgb), mask))
        canvas = np.pad(clean, ((SIZE, SIZE), (SIZE, SIZE), (0, 0)), mode="reflect")
        canvas[SIZE : 2 * SIZE, SIZE : 2 * SIZE] = rgb
        self.image = Image.fromarray(canvas)
        self.region = Image.fromarray(np.pad(mask.astype("uint8") * 255, SIZE))
        self.y, self.x = [axis + 0.5 - SIZE / 2 for axis in np.nonzero(mask)]

    def plan(self, step, seed, attempt):
        rng = random.Random(f"crisp-v2/{seed}/{step}/{attempt}")
        angle = rng.randrange(360)
        axes = [i for i in (0, 1) if rng.random() < 0.5]
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        sx = -1 if 1 in axes else 1
        sy = -1 if 0 in axes else 1
        # Compute a tight box from foreground pixel centres plus their rotated half-pixel extent.
        u = c * sx * self.x + s * sy * self.y
        v = -s * sx * self.x + c * sy * self.y
        extent = 0.5 * (abs(c) + abs(s))
        span = max(float(np.ptp(u)), float(np.ptp(v))) + 2 * extent
        zoom = min(rng.uniform(1.0, 1.20), (SIZE - 2) / span)

        def place(z):
            low = 1 - zoom * (float(z.min()) - extent)
            high = SIZE - 1 - zoom * (float(z.max()) + extent)
            centre = SIZE / 2 + rng.uniform(-SIZE * 0.06, SIZE * 0.06)
            return min(max(centre, low), high)

        tx, ty = place(u), place(v)
        cols = np.floor(tx + zoom * u).astype(np.intp)
        rows = np.floor(ty + zoom * v).astype(np.intp)
        require(
            0 <= cols.min() and cols.max() < SIZE and 0 <= rows.min() and rows.max() < SIZE,
            "Foreground clipped by affine transform",
        )
        # PIL maps destination centres back to the padded source.
        a, b, d, e = (sx * c / zoom, -sx * s / zoom, sy * s / zoom, sy * c / zoom)
        middle = 1.5 * SIZE
        coeffs = (a, b, middle - a * tx - b * ty, d, e, middle - d * tx - e * ty)

        offset = rng.choice((-1, 1)) * rng.randint(1, 6)
        params = dict(
            view=step, flip=axes, angle=angle, zoom=zoom, center=[tx, ty], offset=offset, attempt=attempt
        )
        return coeffs, rows, cols, params

    def draw(self, step, seed, attempt):
        coeffs, rows, cols, params = self.plan(step, seed, attempt)

        def warp(im):
            return np.asarray(
                im.transform(
                    IMAGE_SIZE, Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BILINEAR
                )
            )

        coverage = warp(self.region)
        region = coverage >= 128
        # At thin edges a mapped centre may land on mostly background after resampling.
        # Preserve its source colour as well as its label, before applying global brightness.
        weak = ~region[rows, cols]
        pixels = warp(self.image).astype(np.int16)
        if weak.any():
            pixels[rows[weak], cols[weak]] = self.foreground[weak]
            region[rows, cols] = True
        pixels = np.clip(pixels + params["offset"], 0, 255).astype(np.uint8)
        return pixels, region, params


def fresh_views(sources, slots, seed, mode=CRISP, *, device="cpu"):
    """A transformed RGB must be unique, even after rounding back to uint8."""
    require(mode in DYNAMIC, "Unsupported dynamic augmentation")
    transforms = [DefectTransform(rgb, m) for rgb, m, _ in sources] if mode == CRISP_V2 else None
    require(device in ("cpu", "cuda"), "Unknown augmentation device")
    gpu = None
    if device == "cuda":
        require(transforms is not None, "CUDA augmentation requires crisp-v2")
        from crisp_qwen.generation.qwen.warp import cuda_views

        # The batch planner and the ordered retry loop each traverse the schedule.
        slots = tuple(slots)
        gpu = cuda_views(transforms, slots, seed)
    seen = set()
    for src, step in slots:
        rgb, mask, row = sources[src]
        for attempt in range(32):
            if step and gpu is not None and attempt == 0:
                x, m, params = next(gpu)
            elif step and transforms is not None:
                x, m, params = transforms[src].draw(step, seed, attempt)
            else:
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
