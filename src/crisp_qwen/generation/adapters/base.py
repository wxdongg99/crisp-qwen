"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

import json
import struct
from contextlib import nullcontext
from dataclasses import dataclass


from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require


def cpu_weights(params):
    return {key: p.detach().cpu() for key, p in params.items()}


@dataclass(frozen=True)
class TrainOptions:
    model: str
    eager: bool = False


@dataclass(frozen=True)
class TailOptions(TrainOptions):
    optimizer: str = "adamw"
    pattern: str = None
    storage: str = None
    no_spatial: bool = False
    projection_lr: float = None
    text_noise: float = 0


def canonical_lora(path):
    """Normalize set-valued PEFT metadata and the unordered safetensors metadata map."""
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = f.read()
    meta = header["__metadata__"]
    key = "lora_adapter_metadata"
    cfg = json.loads(meta[key])
    for name, value in cfg.items():
        if name.endswith(".target_modules") and isinstance(value, list):
            cfg[name] = sorted(value)
    meta[key] = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


class Inference:
    restore_from_export = None

    def bind_inputs(self, data, views, params, settings):
        pass

    def after_backward(self):
        pass

    @staticmethod
    def extra_receipt(folder):
        return {}

    @staticmethod
    def verify_extra(folder, receipt, state):
        pass

    @staticmethod
    def check_steps(state, history):
        optimizer = state["optimizer"]
        entries = optimizer["state"]
        expected = {i for group in optimizer["param_groups"] for i in group["params"]}
        require(
            set(entries) == expected and all(int(v["step"]) == state["step"] for v in entries.values()),
            "Incomplete optimizer state",
        )

    @staticmethod
    def global_context():
        return nullcontext()

    @staticmethod
    def needs_coverage(config):
        return False

    @classmethod
    def checkpoint(cls, folder, config):
        weight_sha = digest(folder / cls.filename)
        receipt = folder / "validation.json"
        if receipt.is_file():
            metadata = read(receipt)
            require(metadata["adapter_sha"] == weight_sha, "Changed checkpoint weights")
            require(
                ("private_sha" in metadata) == (config.get("tune") == "lora_routed"),
                "Missing or unexpected private branches",
            )
            require(
                ("token_sha" in metadata) == ("fabric_token_id" in config),
                "Missing or unexpected token configuration",
            )
        return config, None, dict(adapter=str(folder), weight_sha=weight_sha)

    @staticmethod
    def prompt(row, config):
        return config.get("prompt") or row["caption"]

    @staticmethod
    def text_hook(pipe, spec):
        return None

    @staticmethod
    def load_for_inference(pipe, spec):
        return lambda target: None
