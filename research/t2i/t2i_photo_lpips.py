"""IC-LPIPS of final RGB images, grouped by nearest real training photograph."""

import random

import numpy as np

from crisp_qwen.core.io import require


def clusters(anchor_distance):
    """One row per query, one column per real anchor. The reference resolves ties to the last."""
    x = np.asarray(anchor_distance)
    require(x.ndim == 2 and min(x.shape) > 0 and np.isfinite(x).all() and x.min() >= 0, "Anchor scores")
    return x.shape[1] - 1 - x[:, ::-1].argmin(axis=1)


def within(distance):
    """Mean over unordered pairs. Exclude self distances, retain repeated photos."""
    n = len(distance)
    require(distance.shape == (n, n) and n >= 2, "Need a square matrix of at least two photos")
    return float(distance[np.triu_indices(n, 1)].mean())


def ic_lpips(distance, assignment, anchors, *, cap=50, seed=None):
    """Equally weight clusters with >=2 members. All pairs give the exact expectation of a random cap."""
    d = np.asarray(distance)
    labels = np.asarray(assignment)
    require(
        labels.ndim == 1
        and labels.dtype.kind in "iu"
        and labels.size >= 2
        and labels.min() >= 0
        and labels.max() < anchors
        and cap >= 2
        and d.shape == (labels.size, labels.size)
        and np.isfinite(d).all()
        and d.min() >= 0
        and np.allclose(d, d.T)
        and np.allclose(d.diagonal(), 0),
        "Invalid distance matrix or assignments",
    )
    rng = random.Random(seed) if seed is not None else None
    sizes = np.bincount(labels, minlength=anchors)
    scores = []
    pairs = 0
    for k, n in enumerate(sizes):
        if n < 2:
            continue
        members = np.flatnonzero(labels == k).tolist()
        if rng is not None:
            rng.shuffle(members)
            members = members[:cap]
        scores.append(within(d[np.ix_(members, members)]))
        pairs += len(members) * (len(members) - 1) // 2
    require(scores, "No cluster contains a pair of images")
    return dict(score=float(np.mean(scores)), active=len(scores), pairs=pairs, sizes=sizes.tolist())


def rgb(path):
    """Read an original photograph or a final RGB(A) render at the CRISP evaluation resolution."""
    from PIL import Image

    with Image.open(path) as im:
        image = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        return np.array(image, dtype=np.uint8)


def pixels(batch, device):
    import torch

    require(
        batch.ndim == 4 and batch.dtype == np.uint8 and batch.shape[1:] == (256, 256, 3), "RGB required"
    )
    return (
        torch.as_tensor(batch, device=device)
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255)
        .sub_(0.5)
        .div_(0.5)
    )


def embeddings(model, batch):
    """LPIPS 0.1 with nonnegative learned 1x1 weights is a squared Euclidean distance."""
    import lpips
    import torch

    require(
        model.version == "0.1"
        and model.pnet_type == "vgg"
        and not model.training
        and model.lpips
        and not model.spatial,
        "VGG LPIPS evaluation mode required",
    )
    features = model.net(model.scaling_layer(batch))
    require(len(features) == len(model.lins), "LPIPS layers")
    rows = []
    for x, layer in zip(features, model.lins):
        (weight,) = layer.parameters()
        require(weight.shape == (1, x.shape[1], 1, 1), "Expected one calibration weight per channel")
        scale = (weight / (x.shape[-1] * x.shape[-2])).sqrt()
        rows.append((lpips.normalize_tensor(x) * scale).flatten(1))
    return torch.cat(rows, dim=1)


def matrix(model, images, batch=12, block=32768):
    """One VGG pass per image, then a blocked Gram matrix. No half precision feature archive."""
    import torch

    require(batch > 0 and block > 0 and len(images) > 1, "Empty image bank")
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            vec = embeddings(model, pixels(images[start : start + batch], device))
            if start == 0:
                bank = vec.new_empty((len(images), vec.shape[1]))
            bank[start : start + len(vec)].copy_(vec)
            del vec
        gram = torch.zeros((len(images), len(images)), device=device, dtype=torch.float64)
        for tile in bank.split(block, dim=1):
            gram.add_(tile @ tile.T)
        d = gram.diagonal()[:, None] + gram.diagonal()[None, :] - 2 * gram
        result = d.cpu().numpy()
    require(
        np.isfinite(result).all()
        and result.min() >= -1.0e-6
        and np.allclose(result, result.T, atol=1.0e-6),
        "Non-finite or asymmetric LPIPS distances",
    )
    return np.maximum((result + result.T) * 0.5, 0)
