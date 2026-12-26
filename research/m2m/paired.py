"""Paired flow matching with an optional spatial residual penalty.

Both trajectories start at the SAME noise and have the SAME sigma. Each network
call sees its own text and noisy image only. Never supply the other trajectory,
a normal photograph, or a segmentation mask as a network input here.
"""

import math

import torch
from torch.nn import functional as F

from crisp_qwen.core.io import require


def paired_inputs(defect, reference, noise, sigma):
    """Latents are [batch, tokens, channels], sigma is [batch]."""
    require(defect.ndim == 3 and defect.shape == reference.shape == noise.shape, "Paired flow shape")
    require(sigma.shape == defect.shape[:1], "One time per pair")
    weight = sigma.to(defect).view(-1, 1, 1)
    return tuple((1 - weight) * x + weight * noise for x in (defect, reference))


def velocity_losses(positive, normal, defect, reference, noise):
    """Mean flow error and unweighted, signed error in the defect displacement."""
    require(
        positive.shape == normal.shape == noise.shape == defect.shape == reference.shape,
        "Unpaired velocities",
    )
    a = positive.float() - (noise.float() - defect.float())
    b = normal.float() - (noise.float() - reference.float())
    # At the optimum v_normal - v_defect = z_defect - z_normal.
    return (a.square().mean() + b.square().mean()) / 2, b - a


def footprint(mask, side, border=0.25):
    """Give every hit token full credit, and a reduced credit to the immediate neighbourhood."""
    require(mask.ndim == 3 and mask.dtype == torch.bool, "Binary masks required")
    require(0 <= border <= 1 and side > 0, "Invalid coverage")
    core = F.adaptive_max_pool2d(mask[:, None].float(), side)
    return torch.maximum(core, border * F.max_pool2d(core, 3, 1, 1))


def spatial_losses(error, weight):
    """Per-image weighted squared errors of value, first and second spatial differences.

    A difference is kept when either endpoint (or its centre) is trusted. No
    wraparound. Under iid errors the filters have squared norms 1, 2 and 6.
    The normalizers equalize those scales without assuming an iid data model.
    """
    n, tokens, channels = error.shape
    side = math.isqrt(tokens)
    require(side >= 3 and tokens == side * side, "Expected a square latent grid")
    require(weight.shape == (n, 1, side, side), "Footprint layout")
    z = error.transpose(1, 2).reshape(n, channels, side, side).float()

    def penalty(x, w):
        num = (x.square().mean(1, keepdim=True) * w).sum((1, 2, 3))
        return (num / w.sum((1, 2, 3)).clamp_min(1e-8)).mean()

    def changes(x, w):
        d = x[..., 1:] - x[..., :-1]
        u = torch.maximum(w[..., 1:], w[..., :-1])
        dd = d[..., 1:] - d[..., :-1]
        return penalty(d, u), penalty(dd, torch.maximum(u[..., 1:], u[..., :-1]))

    dx, dxx = changes(z, weight)
    dy, dyy = changes(z.transpose(-2, -1), weight.transpose(-2, -1))
    return penalty(z, weight), (dx + dy) / 4, (dxx + dyy) / 12


def residual_loss(error, weight, order=2):
    """Ablation by spatial order, with matched total coefficient."""
    require(order in (0, 1, 2), "Choose 0, 1 or 2 spatial orders")
    parts = spatial_losses(error, weight)
    return (parts[0] + 0.2 * sum(parts[1 : order + 1])) / (1 + 0.2 * order)
