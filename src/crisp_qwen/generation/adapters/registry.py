"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require
from crisp_qwen.generation.adapters.compact import DELTA, save_delta


from crisp_qwen.generation.adapters.base import Inference as Inference, cpu_weights
from crisp_qwen.generation.adapters.lora import LoRA as LoRA
from importlib import import_module
from collections import UserDict


class Adapters(UserDict):
    """Resolve optional implementations only when the run requests that weight type."""

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if isinstance(value, str):
            module, cls = value.split(":")
            return getattr(import_module(f"{__package__}.{module}"), cls)
        return value


class Compact(Inference):
    filename = DELTA
    restore_from_export = None

    @staticmethod
    def save(net, params, path, base, config):
        master = cpu_weights(params)
        save_delta(master, base, path, config["initial"])
        return master


ADAPTERS = Adapters(
    lora=LoRA, lora_routed="routed:SharedPrivateLoRA", tail="dit:Tail", lora_tokens="embedding:TokenLoRA"
)
INFERENCE = Adapters(ADAPTERS.data, tokens="embedding:Tokens", qwen=Inference)


def storage(config):
    return Compact if config.get("storage") == "compact" else ADAPTERS[config.get("tune", "lora")]


def restore_weights(folder, state, params, receipt):
    codec = storage(state["config"])
    artifact = folder / codec.filename
    codec.verify_extra(folder, receipt, state)
    if codec.restore_from_export:
        codec.restore_from_export(params, artifact, receipt["adapter_sha"])
        return
    weights = state["trainable"]
    require(
        digest(artifact) == receipt["adapter_sha"] and weights.keys() == params.keys(),
        "Checkpoint export mismatch",
    )
    for key, param in params.items():
        v = weights[key]
        require(v.dtype == param.dtype and v.shape == param.shape, f"Unexpected state tensor {key}")
        param.data.copy_(v)
