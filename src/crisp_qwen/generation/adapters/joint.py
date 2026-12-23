"""Live Qwen3-VL conditioning for joint fabric inversion and shared DiT LoRA."""

from collections import Counter

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require
from crisp_qwen.core.images import mark
from crisp_qwen.data.zju.pairs import prompt_for
from crisp_qwen.generation.qwen.prompt_graph import PromptGraph, guide_tokens
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.generation.adapters.tokens import FabricTokens, save_bank

PREFIX = "fabric_token."
TOKENS = "tokens.safetensors"


class LivePrompt:
    """One leaf per fabric. Only the selected leaf participates in the current update."""

    def __init__(self, pipe, device, views, arrays, bank):
        self.device = device
        self.tokens = FabricTokens(pipe)
        self.tokens.handle.remove()
        self.labels = []
        self.inputs = []
        require(digest(arrays) == views["arrays_sha256"], "Changed view pixels")
        with np.load(arrays) as data:
            images, masks = data["target"], data["mask"]
        require(len(images) == len(masks) == len(views["rows"]), "View count mismatch")
        for row, x, m in zip(views["rows"], images, masks):
            label = row["key"].split("_", 1)[0]
            require(label in CLASSES and row["caption"] == prompt_for(label), "Prompt/target mismatch")
            inputs = guide_tokens(pipe, row["caption"], mark(Image.fromarray(x), m))
            require(
                int((inputs.input_ids == self.tokens.token_id).sum()) == 1, "Expected one pattern slot"
            )
            self.inputs.append(inputs)
            self.labels.append(label)
        with torch.cuda.device(device), torch.no_grad():
            self.graph = PromptGraph(
                pipe,
                self.inputs[0],
                device,
                learnable=(self.tokens.token_id, self.tokens.bank[CLASSES[0]]),
            )
            for name in CLASSES:
                i = self.labels.index(name)
                e, pad = self.graph.encode(self.inputs[i], self.tokens.bank[name])
                require(
                    torch.equal(e.cpu()[0], bank["prompt"][i])
                    and torch.equal(pad, bank["img_mask"][:, : pad.shape[1]]),
                    "Initial token or slot layout changed",
                )
        print(
            "verified initial conditioning",
            self.tokens.token_id,
            self.tokens.initial.std().item(),
            flush=True,
        )

    def __call__(self, i):
        with torch.cuda.device(self.device):
            self.tokens.bank.zero_grad(set_to_none=True)
            word = self.tokens.bank[self.labels[i]]
            out, _ = self.graph.encode(self.inputs[i], word)
            require(not torch.is_grad_enabled() or out.requires_grad, "Detached token")
            return out

    def parameters(self):
        return {PREFIX + name: self.tokens.bank[name] for name in CLASSES}


def write_tokens(folder, params, token_id):
    save_bank(folder / TOKENS, {name: params[PREFIX + name] for name in CLASSES}, token_id)


def check_tokens(folder, receipt, params=None):
    file = folder / TOKENS
    require(digest(file) == receipt.get("token_sha"), "Token digest mismatch")
    if params is not None:
        saved = load_file(str(file))
        require(
            set(saved) == set(CLASSES)
            and all(torch.equal(v, params[PREFIX + k]) for k, v in saved.items()),
            "Wrong token export",
        )
    return file


def check_steps(state, history):
    """Fused AdamW only advances leaves with a gradient. Other fabrics keep their own clocks."""
    counts = Counter(row["key"].split("_", 1)[0] for row in history)
    ids = state["optimizer"]["param_groups"][0]["params"]
    names = list(state["trainable"])
    states = state["optimizer"]["state"]
    require(
        len(ids) == len(names) and set(counts) <= set(CLASSES) and ids == list(range(len(ids))),
        "Bad parameter map",
    )
    require(names[-len(CLASSES) :] == [PREFIX + k for k in CLASSES], "Wrong fabric leaves")
    require(len(history) == state["step"] and set(states) <= set(ids), "Bad optimizer history")
    for name, idx in zip(names, ids):
        expected = counts[name[len(PREFIX) :]] if name.startswith(PREFIX) else len(history)
        require(
            (expected > 0) == (idx in states) and (not expected or int(states[idx]["step"]) == expected),
            "Wrong optimizer step: " + name,
        )
