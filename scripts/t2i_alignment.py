"""Training-only output-head diagnostics for text-to-mask flow matching."""

import math

from zju_common import require


def lar(x_energy, y_energy, weight_energy, width):
    """Eq. 1 of arXiv:2605.28975 from sums of squares for X, WX and W."""
    require(width > 1 and min(x_energy, y_energy, weight_energy) > 0, "Undefined alignment")
    return 1.0 + math.log(y_energy / (weight_energy * x_energy)) / (2 * math.log(width))


def centered(x):
    """Keep the four noise levels separate while centering across spatial observations."""
    return x - x.mean(dim=1, keepdim=True)


def effective_rank(features):
    """Mean entropy rank of the four centered, unnormalized feature covariance matrices."""
    import torch

    x = centered(features.double())
    gram = x.transpose(1, 2) @ x
    ev = torch.linalg.eigvalsh(gram).clamp_min(0)
    total = ev.sum(-1, keepdim=True)
    p = ev / total.clamp_min(1e-30)
    rank = (-torch.special.xlogy(p, p).sum(-1)).exp()
    return torch.where(total.squeeze(-1) > 0, rank, 0.0).mean().item()


def extract(net, prompt, draws):
    """Only the final image positions contribute. Neither training targets nor validation loss are scored."""
    import torch
    from t2i_validation import predict

    head = net.proj_out
    require(
        head.bias is None and not head.weight.requires_grad, "Expected the frozen linear velocity head"
    )
    energies, outputs, estimates = [], [], []
    w = head.weight.float()
    captures = []

    def save_input(module, args):
        captures.append(args[0])

    hook = head.register_forward_pre_hook(save_input)
    try:
        for tokens, active, times, sigmas in draws:
            predict(net, prompt, tokens, times)
            require(len(captures) == 1, "Expected one velocity projection")
            h = captures.pop()[:, -tokens.shape[1] :].float()
            # Recompute the small head in FP32, with no bias, as required by the LAR definition.
            y = h @ w.T
            x2 = h.square().sum(-1)
            y2 = y.square().sum(-1)
            energies.append(torch.stack([x2.sum(), y2.sum(), x2[:, active].sum(), y2[:, active].sum()]))
            outputs.append(y[:, active])
            estimates.append(tokens[:, active].float() - sigmas[:, None, None].float() * outputs[-1])
    finally:
        hook.remove()
    x2, y2, fgx, fgy = torch.stack(energies).double().sum(0).tolist()
    w2 = w.square().sum().item()
    y = torch.cat(outputs, dim=1)
    require(y.shape[1] > 1, "Too few training foreground positions")
    metrics = dict(
        fg_tokens=y.shape[1],
        lar=lar(x2, y2, w2, w.shape[1]),
        fg_lar=lar(fgx, fgy, w2, w.shape[1]),
        rank=effective_rank(y),
        clean_rank=effective_rank(torch.cat(estimates, dim=1)),
    )
    return metrics, centered(y).flatten()


class Trace:
    """A causal trace. Keep the initial representation and only one previous change vector."""

    def __init__(self):
        self.base = None
        self.last = None

    def update(self, step, metrics, representation):
        import torch

        row = dict(step=step, **metrics, correlation=None)
        require(all(math.isfinite(v) for v in metrics.values()), "Invalid feature diagnostic")
        if self.base is None:
            require(step == 0, "Missing step-zero reference")
            self.base = representation.detach().clone()
        else:
            delta = representation - self.base
            if self.last is not None and delta.norm() > 0 and self.last.norm() > 0:
                row["correlation"] = torch.nn.functional.cosine_similarity(
                    delta.double(), self.last.double(), dim=0
                ).item()
            self.last = delta.detach()
        return row


def measure(net, inputs, traces, step):
    from t2i_validation import evaluating

    with evaluating(net):
        return {
            key: traces[key].update(step, *extract(net, emb, batches))
            for key, (emb, batches) in inputs.items()
        }


def support_inputs(panel, meta, arm, pipe, prompts):
    """One original mask per training source, even when the dataset repeats or augments it."""
    import numpy as np
    import torch
    from PIL import Image
    from dataset_spec import component
    from t2i_validation import fixed_input
    from zju_common import digest, hash_bytes, read

    path = panel / (arm + ".json")
    require(digest(path) == meta["targets"][arm], "Changed training index")
    targets = {}
    for r in read(path)["rows"]:
        if r["pixels"] == meta["rows"][r["source"]]["pixels"]:
            targets.setdefault(r["source"], r)
    cache = {}
    for key, group in meta["groups"].items():
        batches = []
        for idx in group["support"]:
            r = targets[idx]
            original = meta["rows"][idx]
            require(
                original["role"] == "support" and original["group"] == r["group"] == key,
                "Unexpected training source",
            )
            file = panel / arm / component(r["file"])
            require(digest(file) == r["sha"], "Training example changed")
            with Image.open(file) as im:
                mask = np.asarray(im.convert("L")) > 0
            require(
                mask.shape == (256, 256) and hash_bytes(mask) == r["pixels"], "Mismatched support pixels"
            )
            tokens, _, times, sigmas = fixed_input(pipe, mask, idx)
            grid = int(tokens.shape[1] ** 0.5)
            active = (
                torch.from_numpy(mask)
                .reshape(grid, 256 // grid, grid, 256 // grid)
                .any(dim=(1, 3))
                .flatten()
            )
            batches.append((tokens.cpu(), active, times.cpu(), sigmas.cpu()))
        cache[key] = (prompts[key].cpu(), batches)
    return cache


def votes(previous, current, rule, threshold=None):
    """Single causal transition. A step-zero reference is required before either endpoint."""
    if rule == "decline":
        return current["lar"] < previous["lar"]
    if rule == "lar":
        return abs(current["fg_lar"] - previous["fg_lar"]) <= threshold
    if rule in ("rank", "clean_rank"):
        return previous[rule] > 0 and abs(current[rule] / previous[rule] - 1) <= threshold
    if rule == "corr":
        return current["correlation"] is not None and current["correlation"] >= threshold
    if rule == "lar_corr":
        return votes(previous, current, "lar", 0.0005) and votes(previous, current, "corr", 0.97)
    if rule == "joint":
        return votes(previous, current, "rank", 0.02) and votes(previous, current, "corr", 0.97)
    raise ValueError(f"Unknown alignment diagnostic: {rule}")


def first_signal(rows, rule, threshold=None):
    """Return the first two consecutive qualifying transitions, or None when the budget runs out."""
    require(rows and rows[0]["step"] == 0, "Alignment must start with step zero")
    last = False
    for a, b in zip(rows[1:], rows[2:]):
        require(a["step"] < b["step"], "Unordered trace")
        yes = votes(a, b, rule, threshold)
        if yes and last:
            return b["step"]
        last = yes
    return None
