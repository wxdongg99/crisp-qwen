"""Exact per-update LoRA EMA, distinct from the raw optimizer checkpoint."""

from contextlib import contextmanager
from crisp_qwen.core.io import atomic_target, require
from research.t2i.t2i_policy import DECAY

STATE = "ema.pt"
WEIGHTS = "pytorch_lora_weights.safetensors"


class Shadow:
    """Average actual A and B separately. The product of averages differs from the average of BA."""

    def __init__(self, parameters, decay=DECAY):
        require(0 < decay < 1 and len(parameters) > 0, "Bad EMA")
        self.live = list(parameters)
        self.values = [p.detach().float().clone() for p in self.live]
        self.decay = decay
        self.step = 0

    def update(self, step):
        import torch

        require(step == self.step + 1, "Missed or duplicate EMA update")
        with torch.no_grad():
            torch._foreach_mul_(self.values, self.decay)
            torch._foreach_add_(
                self.values, [p.detach().float() for p in self.live], alpha=1 - self.decay
            )
        self.step = step


def factor_names(net, params):
    from peft import get_peft_model_state_dict

    state = get_peft_model_state_dict(net)
    names = {v.data_ptr(): "transformer." + k for k, v in state.items()}
    require(
        len(names) == len(state) == len(params) and set(names) == {p.data_ptr() for p in params},
        "PEFT and optimizer factors differ",
    )
    return [names[p.data_ptr()] for p in params]


def read_state(folder, step, live):
    import torch

    saved = torch.load(folder / STATE, map_location="cpu", weights_only=True)
    values = saved["factors"]
    require(
        saved["step"] == step and saved["decay"] == DECAY and values.keys() == live.keys(),
        "Wrong EMA checkpoint, factor names or decay",
    )
    for key, value in values.items():
        require(
            value.shape == live[key].shape
            and value.dtype == torch.float32
            and torch.isfinite(value).all(),
            f"Invalid EMA factor {key}",
        )
    return values


def export_ema(folder, step, dest, *, verify=False):
    """Keep the original adapter metadata. Recovery never promotes a raw final export to EMA."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from crisp_qwen.generation.adapters.base import canonical_lora

    raw = load_file(str(folder / WEIGHTS))
    avg = read_state(folder, step, raw)
    expected = {k: v.to(raw[k].dtype).contiguous() for k, v in avg.items()}

    def equal(actual, ref):
        return actual.keys() == ref.keys() and all(
            actual[k].dtype == ref[k].dtype and torch.equal(actual[k], ref[k]) for k in ref
        )

    if dest.exists():
        actual = load_file(str(dest))
        if verify:
            require(equal(actual, expected), "Snapshot does not contain EMA weights")
            return
        require(
            equal(actual, expected) or equal(actual, raw),
            "Existing export differs from both raw and EMA weights",
        )
    require(not verify, "Missing EMA export")
    with safe_open(str(folder / WEIGHTS), framework="pt", device="cpu") as f:
        metadata = f.metadata()
    with atomic_target(dest) as tmp:
        save_file(expected, str(tmp), metadata=metadata)
        if metadata and "lora_adapter_metadata" in metadata:
            canonical_lora(tmp)


class AdapterEMA:
    """Own a single FP32 shadow, matched by PEFT tensor identity rather than dictionary order."""

    def __init__(self, net, optimizer):
        import torch

        require(isinstance(optimizer, torch.optim.AdamW), "Expected AdamW")
        params = [p for g in optimizer.param_groups for p in g["params"] if p.requires_grad]
        self.names = factor_names(net, params)
        self.shadow = Shadow(params)
        optimizer.register_step_post_hook(self.advance)

    def advance(self, *_):
        self.shadow.update(self.shadow.step + 1)

    def save(self, folder, step):
        import torch

        require(self.shadow.step == step, "Missed EMA update")
        factors = {k: v.detach().cpu() for k, v in zip(self.names, self.shadow.values)}
        torch.save(dict(step=step, decay=DECAY, factors=factors), folder / STATE)

    def restore(self, folder, step):
        factors = read_state(folder, step, dict(zip(self.names, self.shadow.live)))
        for name, value in zip(self.names, self.shadow.values):
            value.copy_(factors[name])
        self.shadow.step = step

    @contextmanager
    def applied(self):
        """Only validation sees averaged factors. Restore even on a failed forward."""
        import torch

        with torch.no_grad():
            raw = [p.detach().clone() for p in self.shadow.live]
            try:
                for p, v in zip(self.shadow.live, self.shadow.values):
                    p.copy_(v)
                yield
            finally:
                for p, v in zip(self.shadow.live, raw):
                    p.copy_(v)
