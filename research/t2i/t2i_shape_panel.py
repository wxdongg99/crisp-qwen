"""All-pairs mask similarity on a common long side, and class-conditional distribution diagnostics."""

import numpy as np

from crisp_qwen.core.io import require


def normalize(masks, side=256):
    """The same bounding-box crop and nearest-neighbour rule as the dense mask study."""
    from research.t2i.t2i_dense_score import standard_shape

    require(len(masks) > 0 and 0 < side <= 256, "Unexpected panel size")
    panel = np.zeros((len(masks), side, side), dtype=bool)
    for index, mask in enumerate(masks):
        require(
            mask.ndim == 2 and max(mask.shape) <= side and mask.dtype == bool,
            "Expected a binary mask, without downsampling",
        )
        a = standard_shape(mask, side)
        require(a.any(), "Mask vanished")
        h, w = a.shape
        panel[index, :h, :w] = a
    return panel


def intersections(panel, device="cuda", tile=8):
    """Peak integer intersections over translations, quarter turns and reflections.

    Pad to twice the side length for linear cross-correlation. A mask's position in its original
    square does not affect the maximum over shifts. Factor transforms once per mask, process
    only upper triangular blocks and avoid storing any correlation maps between blocks.
    """
    import torch

    a = np.asarray(panel)
    require(
        a.ndim == 3
        and a.shape[1] == a.shape[2]
        and 0 < a.shape[1] <= 256
        and len(a) > 0
        and a.dtype == np.bool_
        and tile > 0,
        "Expected binary square masks",
    )
    areas = a.sum(axis=(1, 2))
    require(areas.min() > 0, "Empty mask")
    n, side, _ = a.shape
    size = (side * 2,) * 2
    with torch.inference_mode():
        x = torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)
        spec = torch.empty((8, n, size[0], side + 1), device=device, dtype=torch.complex64)
        for k in range(4):
            rotated = torch.rot90(x, k, (-2, -1))
            for flip, t in enumerate((rotated, rotated.flip(-1))):
                spec[2 * k + flip].copy_(torch.fft.rfft2(t, s=size))
        out = torch.zeros((n, n), device=device, dtype=torch.float32)
        for i in range(0, n, tile):
            u = slice(i, i + tile)
            left = spec[0, u].conj_physical()
            for j in range(i, n, tile):
                v = slice(j, j + tile)
                prod = left[None, :, None] * spec[:, None, v]
                peaks = torch.fft.irfft2(prod, s=size).amax(dim=(-1, -2)).amax(dim=0)
                out[u, v] = peaks
                if i != j:
                    out[v, u] = peaks.T
                del prod, peaks
        values = out.cpu().numpy()
    rounded = values.round()
    residual = float(np.abs(values - rounded).max())
    hits = rounded.astype(np.int32)
    require(
        residual < 0.125
        and np.array_equal(hits, hits.T)
        and np.array_equal(hits.diagonal(), areas)
        and (hits > 0).all()
        and (hits <= np.minimum.outer(areas, areas)).all(),
        "Inconsistent FFT peak",
    )
    return hits, residual


def iou(hits):
    hits = np.asarray(hits, dtype=np.int64)
    areas = hits.diagonal()
    require(
        (areas > 0).all()
        and np.array_equal(hits, hits.T)
        and (hits >= 0).all()
        and (hits <= np.minimum.outer(areas, areas)).all(),
        "Invalid overlaps",
    )
    return hits / (np.add.outer(areas, areas) - hits)


def diversity(sim):
    require(sim.shape[0] == sim.shape[1] and len(sim) > 1, "Need at least two masks")
    pairs = sim[np.triu_indices(len(sim), 1)]
    return dict(diversity=float(1 - pairs.mean()), near80=float((pairs >= 0.8).mean()), pairs=len(pairs))


def nearest_label(sim, labels, target):
    """Nearest labelled template, with credit split equally across tied classes."""
    labels = np.asarray(labels)
    groups = np.unique(labels)
    require(sim.shape[1] == len(labels) and target in groups, "Unmatched labels")
    maxima = np.stack([sim[:, labels == g].max(axis=1) for g in groups], axis=1)
    best = maxima == maxima.max(axis=1, keepdims=True)
    return best[:, groups.tolist().index(target)] / best.sum(axis=1)


def two_way(generated, real, cross):
    """Both nearest-neighbour directions and an all-pairs distribution contrast, within a class."""
    require(cross.shape == (len(generated), len(real)), "Cross panel mismatch")
    g = diversity(generated)
    r = diversity(real)
    fidelity = cross.max(axis=1)
    coverage = cross.max(axis=0)
    return dict(
        **g,
        real_diversity=r["diversity"],
        diversity_gap=abs(g["diversity"] - r["diversity"]),
        fidelity=float(fidelity.mean()),
        coverage=float(coverage.mean()),
        real50=float((coverage >= 0.5).mean()),
        generated50=float((fidelity >= 0.5).mean()),
        contrast=float(2 * (1 - cross.mean()) - g["diversity"] - r["diversity"]),
    )


def geometry(masks):
    """Keep native area and position entirely separate from normalized shape."""
    from scipy.ndimage import label

    area = []
    centres = []
    pieces = []
    for x in masks:
        ycol, xcol = x.nonzero()
        require(len(ycol) > 0, "Empty geometry")
        area.append(len(ycol))
        centres.append(((xcol.mean() + 0.5) / x.shape[1], (ycol.mean() + 0.5) / x.shape[0]))
        pieces.append(label(x, structure=np.ones((3, 3), dtype=bool))[1])
    return np.asarray(area), np.array(centres), np.asarray(pieces)


def distribution(x, y):
    """Within-defect Wasserstein distances and 2D energy distance for normalized centroids."""
    from scipy.spatial.distance import cdist
    from scipy.stats import wasserstein_distance

    a, p, u = x
    b, q, v = y
    square = 2 * cdist(p, q).mean() - cdist(p, p).mean() - cdist(q, q).mean()
    return dict(
        area_median=float(np.median(a)),
        real_area_median=float(np.median(b)),
        area_w1=float(wasserstein_distance(np.log2(a), np.log2(b))),
        position=float(np.sqrt(max(0, square))),
        pieces_w1=float(wasserstein_distance(u, v)),
        tiny=float((a <= 16).mean()),
        real_tiny=float((b <= 16).mean()),
    )
