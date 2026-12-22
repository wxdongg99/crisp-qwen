"""CUDA-only implementation of the crisp-v2 256px RGB + coverage warp.

Imported lazily by zju_augment. Pack adjacent R,G,B,coverage bytes as int32 so
the sign bit implements the CPU threshold (coverage >= 128). Keep FP64 and
disable FMA for both affine coordinates and interpolation to match PIL's casts.
"""

import numpy as np
import torch
import triton
import triton.language as tl

from crisp_qwen.core.io import require
from crisp_qwen.core.geometry import SIZE


@triton.jit
def _warp(bank, ids, params, replacements, result, S: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    image = tl.load(ids + b)
    x = (pos % S).to(tl.float64) + 0.5
    y = (pos // S).to(tl.float64) + 0.5
    p = params + b * 7
    fx = tl.load(p) * x + tl.load(p + 1) * y + tl.load(p + 2) - 0.5
    fy = tl.load(p + 3) * x + tl.load(p + 4) * y + tl.load(p + 5) - 0.5
    # Clamp before the gather even for a malformed transform.
    fx = tl.minimum(tl.maximum(fx, 0.0), 3 * S - 2.0)
    fy = tl.minimum(tl.maximum(fy, 0.0), 3 * S - 2.0)
    left = fx.to(tl.int32)
    top = fy.to(tl.int32)
    dx = fx - left
    dy = fy - top
    source = bank + (image * 3 * S + top) * 3 * S + left
    a = tl.load(source)
    c = tl.load(source + 3 * S)
    h = tl.load(source + 1)
    k = tl.load(source + 3 * S + 1)
    # All four channels in one word. The high byte holds coverage.
    packed = tl.full((BLOCK,), 0, tl.int32)
    for channel in tl.static_range(4):
        x0 = ((a >> (8 * channel)) & 255).to(tl.float64)
        x1 = ((h >> (8 * channel)) & 255).to(tl.float64)
        y0 = ((c >> (8 * channel)) & 255).to(tl.float64)
        y1 = ((k >> (8 * channel)) & 255).to(tl.float64)
        lo = x0 + (x1 - x0) * dx
        hi = y0 + (y1 - y0) * dx
        val = (lo + (hi - lo) * dy).to(tl.int32)
        packed = packed | (val << (8 * channel))
    idx = b * S * S + pos
    override = tl.load(replacements + idx)
    final = tl.where((packed >= 0) & (override < 0), override, packed)
    offset = tl.load(p + 6).to(tl.int32)
    out = (final < 0).to(tl.int32) << 24
    for ch in tl.static_range(3):
        z = ((final >> (8 * ch)) & 255) + offset
        out = out | (tl.minimum(tl.maximum(z, 0), 255) << (8 * ch))
    tl.store(result + idx, out)


class _CudaWarp:
    def __init__(self, transforms):
        self.transforms = transforms
        require(np.little_endian and SIZE * SIZE % 256 == 0, "Unsupported RGB packing or tile size")
        canvas = np.stack([np.dstack((np.asarray(t.image), np.asarray(t.region))) for t in transforms])
        require(
            canvas.shape == (len(transforms), 3 * SIZE, 3 * SIZE, 4) and canvas.dtype == np.uint8,
            "Invalid padded sources",
        )
        self.bank = torch.from_numpy(canvas.view(np.int32)).cuda()

    def __call__(self, ids, plans):
        batch = len(ids)
        require(
            len(plans) == batch and min(ids) >= 0 and max(ids) < len(self.transforms), "Bad warp batch"
        )
        params = np.array([(*c, meta["offset"]) for c, _, _, meta in plans], np.float64)
        overrides = np.zeros((batch, SIZE, SIZE, 4), np.uint8)
        for j, (src, (_, rows, cols, _)) in enumerate(zip(ids, plans)):
            overrides[j, rows, cols, :3] = self.transforms[src].foreground
            overrides[j, rows, cols, 3] = 255
        dst = torch.empty((batch, SIZE, SIZE), device="cuda", dtype=torch.int32)
        _warp[(SIZE * SIZE // 256, batch)](
            self.bank,
            torch.tensor(ids, dtype=torch.int32, device="cuda"),
            torch.from_numpy(params).cuda(),
            torch.from_numpy(overrides.view(np.int32)).cuda(),
            dst,
            SIZE,
            256,
            enable_fp_fusion=False,
        )
        out = dst.view(torch.uint8).view(batch, SIZE, SIZE, 4).cpu().numpy()
        return out[:, :, :, :3].copy(), out[:, :, :, 3].astype(bool)


def cuda_views(transforms, slots, seed, batch_size=64):
    """Precompute only first attempts. Keep retries and RGB de-duplication in visit order."""
    draws = [(source, step) for source, step in slots if step]
    if not draws:
        return
    warp = _CudaWarp(transforms)
    checked = set()
    for i in range(0, len(draws), batch_size):
        group = draws[i : i + batch_size]
        plans = [transforms[src].plan(step, seed, 0) for src, step in group]
        pixels, masks = warp([src for src, _ in group], plans)
        for (src, step), plan, x, m in zip(group, plans, pixels, masks):
            if src not in checked:
                ref, mask, _ = transforms[src].draw(step, seed, 0)
                require(
                    np.array_equal(x, ref) and np.array_equal(m, mask),
                    "CUDA augmentation diverged from PIL. Retry with --augment-device cpu.",
                )
                checked.add(src)
            yield x, m, plan[-1]
