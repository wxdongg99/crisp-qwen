"""Shape, size and texture controls for paired binary masks. No validation image drives sampling."""

from functools import lru_cache

import cv2
import numpy as np
from scipy.stats import wasserstein_distance

from crisp_qwen.core.hashing import hash_bytes
from crisp_qwen.core.io import require
from research.t2i.t2i_dense_score import standard_shape
from research.t2i.t2i_masks import symmetries, best_iou, crop
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_selection import quality
from research.t2i.t2i_templates import coverage

# Within each pair, advance only one of the high and low stages from 300 to 800.
PAIRS = {"high300": "AD", "high800": "CB", "low300": "AC", "low800": "DB"}
CUTS = (8, 16, 32)


@lru_cache(maxsize=2)
def grid(side):
    f = np.fft.fftfreq(side, 1 / side)
    return f[:, None] ** 2 + f[None, :] ** 2


def spectrum(m):
    """Energy per foreground pixel at wavelengths <=16 px after scale normalization."""
    side = max(m.shape)
    power = abs(np.fft.fft2(m, s=(side, side), norm="ortho")) ** 2
    return float(power[grid(side) >= 16**2].sum() / m.sum())


def descriptor(m):
    s = standard_shape(m)
    # Relative shape roughness, independent of absolute extent, including small components.
    area = int(s.sum())
    contours = cv2.findContours(s.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    return dict(area_pct=100 * float(m.mean()), fine=spectrum(s), rough=perimeter / area**0.5)


def bank(raw, indices, scaled):
    def template(mask):
        m = standard_shape(mask) if scaled else mask
        return int(m.sum()), symmetries(m)

    return {k: [template(raw[i]) for i in ids] for k, ids in indices.items()}


def lookup(mask, key, templates):
    query = int(mask.sum()), crop(mask)
    own = [best_iou(query, ref) for ref in templates[key]]
    top = max(own)
    ties = 1
    for g, refs in templates.items():
        if g == key:
            continue
        best = 0.0
        for item in refs:
            best = best_iou(query, item, best)
        if best > top:
            return 0.0, own
        ties += int(best == top)
    return 1.0 / ties, own


def measure(m, g, refs):
    native, scaled, held, known = refs
    row = dict(
        pixels=hash_bytes(m),
        usable=bool(valid(m)),
        exact=False,
        area_pct=100 * float(m.mean()),
        match=0.0,
        closest_iou=0.0,
        normalized=0.0,
        similarity=0.0,
        held=0.0,
        held_iou=0.0,
        hits=[],
        val_scores=[],
    )
    if row["usable"]:
        row.update(descriptor(m))
        row["exact"] = row["pixels"] in known
        row["match"], scores = lookup(m, g, native)
        row["closest_iou"] = max(scores)
        row["hits"] = [j for j, x in enumerate(scores) if x == max(scores)]
        shape = standard_shape(m)
        row["normalized"], x = lookup(shape, g, scaled)
        row["similarity"] = max(x)
        row["held"], y = lookup(shape, g, held)
        row["val_scores"] = y
        row["held_iou"] = max(y)
    return row


def transport(rows, truth):
    """Distance to three real references. Lower is closer, not necessarily subjectively better."""
    good = [r for r in rows if r["usable"]]
    require(len(good) >= 2 and len(truth) == 3, "Insufficient observations")
    result = quality(rows, [r["area_pct"] for r in truth])
    collision = coverage([r["hits"] for r in good], len(rows[0]["support_ids"]))
    result.update(
        collision=collision["collision"],
        dominant=collision["dominant"],
        aligned_exact=sum(r["closest_iou"] == 1 for r in good),
        scaled_near=sum(r["similarity"] >= 0.8 for r in good),
        ref_coverage=float(np.max([r["val_scores"] for r in good], axis=0).mean()),
        **{k: float(np.mean([r[k] for r in rows])) for k in ("normalized", "held", "held_iou")},
    )
    for key in ("fine", "rough"):
        v = [r[key] for r in good]
        ref = [r[key] for r in truth]
        result[key] = float(np.mean(v))
        result["real_" + key] = float(np.mean(ref))
        result["gap_" + key] = float(wasserstein_distance(v, ref))
    return result


def relative_difference(a, b):
    """Unaligned displacement in a common pixel frame, plus best aligned, size-free distance."""
    z = a.astype(float) - b
    power = abs(np.fft.fft2(z, norm="ortho")) ** 2
    normalizer = float(a.sum() + b.sum())
    out = {}
    for cut in CUTS:
        mask = grid(256) < cut**2
        out["low" + str(cut)] = float(power[mask].sum() / normalizer)
        out["high" + str(cut)] = float(power[~mask].sum() / normalizer)
    out["area_change"] = abs(float(a.mean() - b.mean())) * 100
    out["centroid"] = float(np.linalg.norm(np.argwhere(a).mean(0) - np.argwhere(b).mean(0)))
    out["iou_change"] = float(1 - (a & b).sum() / (a | b).sum())
    sa, sb = standard_shape(a), standard_shape(b)
    out["aligned_change"] = 1 - best_iou((int(sa.sum()), crop(sa)), (int(sb.sum()), symmetries(sb)))
    out["spectral_change"] = abs(spectrum(sa) - spectrum(sb))
    return out


def cross(masks):
    require(set(masks) == set("ABCD"), "Unpaired route")
    if not all(valid(m) for m in masks.values()):
        return {}
    return {name: relative_difference(masks[one], masks[two]) for name, (one, two) in PAIRS.items()}
