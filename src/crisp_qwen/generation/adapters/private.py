"""Select one independently optimized PEFT branch without recapturing the DiT graph."""

from collections import Counter

import torch
from peft import LoraConfig

from crisp_qwen.core.io import require
from crisp_qwen.data.zju.cohort_ids import CLASSES


def group(name):
    """A PEFT factor ends in lora_A.<adapter>.weight or lora_B.<adapter>.weight."""
    prefix, factor, adapter, weight = name.rsplit(".", 3)
    require(prefix and factor in ("lora_A", "lora_B") and weight == "weight", "Unexpected LoRA parameter")
    return adapter


def factors(params, label):
    return {k: v for k, v in params.items() if group(k) == label}


class PrivateAdapters:
    """The optimizer owns the four banks. Only scratch tensors are bound to the CUDA graph."""

    def __init__(self, net, shared, rank):
        require(0 < rank < net.peft_config["default"].r, "Private rank must be smaller than shared rank")
        net.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=rank,
                lora_dropout=0.0,
                init_lora_weights="gaussian",
                target_modules=list(net.peft_config["default"].target_modules),
            ),
            adapter_name="private",
        )
        net.set_adapter(["default", "private"])
        active = {k: p for k, p in net.named_parameters() if p.requires_grad}
        self.slots = factors(active, "private")
        require(
            len(active) == 2 * len(shared)
            and len(self.slots) == len(shared)
            and all(active[k] is v for k, v in shared.items()),
            "Unexpected shared/private layout",
        )
        for p in self.slots.values():
            p.data = p.data.float()
        # Same random A and zero B at initialization; every branch owns separate FP32 leaves.
        self.banks = {
            label: {
                k.replace(".private.", f".{label}."): torch.nn.Parameter(p.detach().clone())
                for k, p in self.slots.items()
            }
            for label in CLASSES
        }
        self.current = None

    def parameters(self):
        return {k: v for bank in self.banks.values() for k, v in bank.items()}

    @torch.no_grad()
    def select(self, label):
        require(label in self.banks, "Unknown target fabric")
        if self.current is not None:
            for leaf in self.banks[self.current].values():
                leaf.grad = None
        self.current = label
        # Always refresh the selected branch, even for consecutive visits to the same fabric.
        for slot, leaf in zip(self.slots.values(), self.banks[label].values()):
            slot.copy_(leaf)

    def collect(self):
        require(self.current is not None, "Missing target fabric")
        for slot, leaf in zip(self.slots.values(), self.banks[self.current].values()):
            require(slot.grad is not None and leaf.grad is None, "Stale or missing private gradient")
            leaf.grad = slot.grad


def check_steps(state, history):
    visits = Counter(row["key"].split("_", 1)[0] for row in history)
    require(set(visits) <= set(CLASSES) and len(history) == state["step"], "Bad fabric history")
    groups = state["optimizer"]["param_groups"]
    params = state["trainable"]
    entries = state["optimizer"]["state"]
    require(
        len(groups) == 1
        and groups[0]["params"] == list(range(len(params)))
        and set(entries) <= set(groups[0]["params"]),
        "Incorrect parameter ordering",
    )
    expected = set(CLASSES) | {"default"}
    counts = Counter(group(name) for name in params)
    require(set(counts) == expected and len(set(counts.values())) == 1, "Missing branch factors")
    for idx, name in enumerate(params):
        label = group(name)
        n = len(history) if label == "default" else visits[label]
        require(
            (n > 0) == (idx in entries) and (not n or int(entries[idx]["step"]) == n),
            f"Wrong optimizer clock for {name}",
        )


def matrices(params, label):
    return {"transformer." + k.replace(f".{label}.", "."): p for k, p in factors(params, label).items()}
