"""Shared Qwen fabric embedding substitution for training and editing."""

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from crisp_qwen.core.io import require
from crisp_qwen.data.zju.cohort_ids import CLASSES


def save_bank(path, bank, token_id):
    require(set(bank) == set(CLASSES), "Incomplete token bank")
    values = {k: v.detach().cpu().contiguous() for k, v in bank.items()}
    require(
        all(v.ndim == 1 and v.dtype == torch.float32 and v.isfinite().all() for v in values.values()),
        "Invalid token weights",
    )
    save_file(values, str(path), metadata={"replacement": "pattern", "token_id": str(token_id)})


class FabricTokens:
    def __init__(self, pipe, path=None):
        table = pipe.text_encoder.get_input_embeddings()
        (self.token_id,) = pipe.processor.tokenizer.encode("pattern", add_special_tokens=False)
        self.initial = table.weight[self.token_id].detach().float().clone()
        loaded = load_file(str(path)) if path else {}
        if path:
            require(set(loaded) == set(CLASSES), "Incomplete token bank")
            require(
                all(v.shape == self.initial.shape and torch.isfinite(v).all() for v in loaded.values()),
                "Invalid token bank",
            )
        self.bank = nn.ParameterDict(
            {
                k: nn.Parameter((loaded[k].to(self.initial) if path else self.initial).clone())
                for k in CLASSES
            }
        )
        self.label = None
        self.handle = table.register_forward_hook(self.replace)

    def replace(self, module, inputs, output):
        if self.label is None:
            return output
        mask = inputs[0] == self.token_id
        if not (mask.sum(1) == 1).all():
            raise ValueError("Expected one 'pattern' token per instruction")
        return torch.where(mask.unsqueeze(-1), self.bank[self.label].to(output), output)

    def save(self, path):
        save_bank(path, self.bank, self.token_id)
