"""Causal, training-only diagnostics for fixed mask LoRA probes."""

import math

import numpy as np

from crisp_qwen.core.io import require


def spectrum(a, b):
    """Exact nonzero singular values of BA via two thin QR decompositions."""
    ra = np.linalg.qr(np.asarray(a, dtype=np.float64).T, mode="r")
    rb = np.linalg.qr(np.asarray(b, dtype=np.float64), mode="r")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    energy = float(s @ s)
    require(math.isfinite(energy) and energy > 0, "Undefined spectrum for a zero update")
    p = s**2 / energy
    valid = p[p > 0]
    return dict(p=p.tolist(), energy=energy, rank=math.exp(-float(valid @ np.log(valid))))


def energies(x, a, bt_b):
    """Squared input and LoRA-branch output norms by noise level. No dense BA."""
    import torch

    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        u = x @ a.T
        return torch.stack([x.square().sum((1, 2)), ((u @ bt_b) * u).sum((1, 2))], dim=-1)


class Changes:
    """Compare movement relative to the frozen model, separately at each sigma."""

    def __init__(self):
        self.base = self.last = None

    def update(self, y):
        import torch

        if self.base is None:
            self.base = y.detach().clone()
            return None
        delta = (y - self.base).reshape(len(y), -1).double()
        prev, self.last = self.last, delta
        if prev is None:
            return None
        norm = delta.norm(dim=1)
        old = prev.norm(dim=1)
        require(bool(((norm > 0) & (old > 0)).all()), "Undefined correlation for zero movement")
        dot = (prev * delta).sum(dim=1)
        return dict(
            cos=(dot / (norm * old)).tolist(),
            pooled=torch.nn.functional.cosine_similarity(prev.flatten(), delta.flatten(), dim=0).item(),
            share=(norm.square() / norm.square().sum()).tolist(),
        )


def log_changes(values):
    """Per 100 updates. An acceleration is stamped at the last of the three observations."""
    v = [None]
    for a, b in zip(values, values[1:]):
        v.append(math.log(b / a) if a is not None and b is not None else None)
    acc = [None] + [b - a if a is not None and b is not None else None for a, b in zip(v, v[1:])]
    return v, acc


def policy(rows):
    """Apply fixed thresholds to prefixes only. None distinguishes fallback from a true 1k hit."""
    require(
        rows
        and len(rows) <= 11
        and all(
            set(r) == {"step", "rank", "clean", "cos", "pooled"} and r["step"] == 100 * i
            for i, r in enumerate(rows)
        ),
        "Unexpected data in training-only prefix",
    )
    methods = (
        "joint",
        "corr",
        "balanced",
        "high",
        "low",
        "rank",
        "slow_rank",
        "slow_clean",
        "slow_joint",
        "s875",
        "s625",
        "s375",
        "s125",
    )
    result = dict.fromkeys(methods)
    prior = {}
    speeds = {k: log_changes([r[k] for r in rows])[0] for k in ("rank", "clean")}
    for i, r in enumerate(rows):
        require(
            math.isfinite(r["clean"])
            and r["clean"] > 0
            and ((i == 0 and r["rank"] is None) or (i > 0 and 0 < r["rank"] <= 4.00001)),
            "Invalid rank",
        )
        if i < 2:
            require(r["cos"] is None and r["pooled"] is None, "Early correlation")
            continue
        values = r["cos"]
        require(
            len(values) == 4 and all(-1.000001 <= x <= 1.000001 for x in [*values, r["pooled"]]),
            "Invalid correlation",
        )
        balanced = sum(values) / 4 >= 0.98
        steady = abs(r["rank"] / rows[i - 1]["rank"] - 1) <= 0.02
        flags = dict(
            joint=steady and balanced,
            corr=r["pooled"] >= 0.98,
            balanced=balanced,
            high=sum(values[:2]) / 2 >= 0.98,
            low=sum(values[2:]) / 2 >= 0.98,
            rank=steady,
        )
        flags.update({key: v >= 0.98 for key, v in zip(methods[-4:], values)})
        for name, yes in flags.items():
            if yes and prior.get(name) and result[name] is None:
                result[name] = r["step"]
        if i >= 5:
            for key, v in speeds.items():
                slowed = max(abs(v[i - 1]), abs(v[i])) <= (abs(v[2]) + abs(v[3])) / 4
                if slowed and result["slow_" + key] is None:
                    result["slow_" + key] = r["step"]
                if (
                    slowed
                    and key == "rank"
                    and balanced
                    and prior["balanced"]
                    and result["slow_joint"] is None
                ):
                    result["slow_joint"] = r["step"]
        prior = flags
    return result
