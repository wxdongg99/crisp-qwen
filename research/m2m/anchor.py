"""Training-free reference control for a first-order flow Euler solver.

The controller observes three *clean estimates*, not three different levels of
the noisy sample. It never calls the denoiser or the decoder. The input mark
and bottom photograph must come from the same condition as the editor.
"""

from collections import deque
import math

import torch
from torch.nn import functional as F

from crisp_qwen.core.io import require


def blind_innovation(older, previous, current, intervals):
    """Predict the middle state without observing it, on a nonuniform grid."""
    before, after = intervals
    middle = older + (current - older) * (before / (before + after))
    return previous - middle


def power(x):
    return x.square().mean(-1, keepdim=True)


def trust(residuals, intervals, core):
    """A relative displacement that persists above the background floor can escape the core."""
    a, b, c = residuals
    innovation = blind_innovation(a, b, c, intervals)
    # Large trend and local interpolation errors both lower our trust in an outward extension.
    variation = 0.25 * power(c - a) + power(innovation)
    consensus = power((a + b + c) / 3)
    background = consensus.masked_fill(core, torch.nan).nanmedian(1, keepdim=True).values
    floor = torch.nan_to_num(background, nan=0.0)
    return ((consensus - 2 * floor) / (consensus + 2 * variation + 1e-8)).clamp(0, 1)


class Anchor:
    """One state per denoising batch. The mark itself is never attenuated directly."""

    def __init__(self, reference, mask, sigmas, *, policy="temporal", start=0.55, strength=0.9):
        require(reference.ndim == 3 and reference.is_floating_point(), "Packed VAE reference required")
        n, tokens, _ = reference.shape
        self.side = math.isqrt(tokens)
        require(self.side**2 == tokens, "Square latents required")
        require(
            mask.ndim == 3 and len(mask) == n and mask.dtype == torch.bool, "One binary mask per item"
        )
        require(mask.flatten(1).any(1).all().item(), "Empty mark")
        require(0 < start <= 1 and 0 <= strength <= 1, "Bad schedule or strength")
        require(policy in {"temporal", "static", "shifted", "value", "fixed-ring"}, "Bad anchor policy")
        self.sigmas = [float(s) for s in sigmas.detach().cpu().tolist()]
        seq = self.sigmas
        require(
            len(seq) >= 4 and seq[-1] == 0 and all(0 <= b < a <= 1.001 for a, b in zip(seq, seq[1:])),
            "Decreasing Euler times ending at 0 required",
        )
        self.ref = reference.float()
        self.policy, self.start, self.strength = policy, start, strength
        core = F.adaptive_max_pool2d(mask.to(reference.device)[:, None].float(), self.side)
        self.core = core.flatten(2).transpose(1, 2).bool()
        neighbour = F.max_pool2d(core, 3, 1, 1)
        outer = F.max_pool2d(neighbour, 3, 1, 1)
        self.zone = (0.75 * neighbour + 0.25 * outer).flatten(2).transpose(1, 2)
        self.history = deque(maxlen=3)
        self.index = 0

    @torch.no_grad()
    def update(self, i, z, velocity, candidate):
        """Adjust the proposed Euler update toward the reference endpoint."""
        require(i == self.index < len(self.sigmas) - 1, "Lost solver alignment")
        require(z.shape == velocity.shape == candidate.shape == self.ref.shape, "Latent shape changed")
        self.index += 1
        s, nxt = self.sigmas[i : i + 2]
        if s >= self.start and self.sigmas[min(i + 2, len(self.sigmas) - 1)] >= self.start:
            return candidate
        residual = z.float() - s * velocity.float() - self.ref
        self.history.append(residual)
        if s >= self.start or len(self.history) < 3 or not self.strength:
            return candidate
        h = (self.sigmas[i - 2] - self.sigmas[i - 1], self.sigmas[i - 1] - s)
        if self.policy in {"static", "fixed-ring"}:
            reliable = 0.0 if self.policy == "static" else 1.0
        elif self.policy == "value":
            reliable = trust([residual] * 3, h, self.core)
        else:
            reliable = trust(self.history, h, self.core)
            if self.policy == "shifted":
                side = self.side
                reliable = (
                    reliable.view(len(z), side, side)
                    .roll((side // 2, side // 2), (1, 2))
                    .reshape_as(reliable)
                )
        ramp = min(1.0, 2 * (1 - s / self.start))
        beta = self.strength * ramp * ((s - nxt) / s)
        # x̂0'=(1-w)x̂0+w*b implies v'=v+w*(x̂0-b)/sigma. Never divide by terminal sigma.
        update = beta * (1 - self.zone * reliable) * residual
        return torch.where(self.core, candidate, (candidate.float() - update).to(candidate.dtype))
