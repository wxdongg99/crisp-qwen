"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.training_utils import _collate_lora_metadata
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from zju_common import digest, require
from zju_compact import DELTA, reference, save_delta
from zju_flow import model_with_lora
from zju_protocol import GUIDE_SLOTS
from zju_tail import (
    PROMPT,
    WEIGHTS,
    TailLoader,
    configure_tail,
    load_tail,
    perturb_text,
    save_tail,
    tail_indices,
)
from zju_tokens import FabricTokens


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
    spatial = False

    @staticmethod
    def prompt(row, config):
        return config.get("prompt") or row["caption"]

    @staticmethod
    def text_hook(pipe, spec):
        return None

    @staticmethod
    def load_for_inference(pipe, spec):
        return lambda target: None


class Tokens(Inference):
    @staticmethod
    def text_hook(pipe, spec):
        return FabricTokens(pipe, spec.weights)


class LoRA(Inference):
    default_lr = 1e-4
    filename = "pytorch_lora_weights.safetensors"
    schedule = "lora"

    def __init__(self, args):
        self.validate(args)
        self.args = TrainOptions(args.model, args.eager)
        self.eager = args.eager
        self.base = None

    @staticmethod
    def validate(a):
        require(
            not (
                a.pattern
                or a.storage == "compact"
                or a.text_noise
                or a.no_spatial
                or a.projection_lr is not None
            ),
            "Pattern, compact, spatial and noise options require a DiT tail",
        )

    @staticmethod
    def load_for_inference(pipe, spec):
        def switch(target):
            if target == "qwen":
                return
            pipe.load_lora_weights(str(spec.weights), local_files_only=True)
            pipe.transformer.eval()
            require(len(pipe.get_active_adapters()) == 1, "Missing adapter")

        return switch

    def attach(self, bank, caption):
        require(caption in (None, PROMPT), "Unknown prompt cache")
        net, params = model_with_lora(self.args.model)
        settings = dict(rank=8, alpha=8)
        if caption:
            settings["prompt"] = caption
        return net, params, settings

    def condition(self, batch, seed):
        return batch

    def prepare(self, flow, batch, trainable):
        flow.prepare(batch, trainable, eager=self.args.eager)

    @staticmethod
    def save(net, params, path, base, config):
        layers = {k: v.detach().bfloat16().cpu() for k, v in get_peft_model_state_dict(net).items()}
        require(
            len(layers) == len(params) and all(v.isfinite().all() for v in layers.values()),
            "Invalid adapter",
        )
        QwenImage21Pipeline.save_lora_weights(
            save_directory=str(path.parent),
            transformer_lora_layers=layers,
            **_collate_lora_metadata({"transformer": net}),
        )
        canonical_lora(path)
        exported = load_file(str(path))
        require(
            all(torch.equal(v, exported["transformer." + k]) for k, v in layers.items()),
            "Adapter export mismatch",
        )
        return cpu_weights(params)


class Tail(Inference):
    spatial = True
    eager = True

    @staticmethod
    def load_for_inference(pipe, spec):
        loader = TailLoader(pipe.transformer, spec.config)

        def switch(target):
            route = spec.routes[target]
            loader.load(Path(route["checkpoint"]), {"adapter_sha": route["weight_sha"]})

        return switch

    default_lr = 5e-6
    filename = WEIGHTS
    restore_from_export = staticmethod(load_tail)
    schedule = "tail"

    def __init__(self, args):
        self.args = TailOptions(**{k: getattr(args, k) for k in TailOptions.__dataclass_fields__})
        self.base = None
        require(
            args.optimizer == "adamw" and 0 <= args.text_noise <= 1,
            "Tail requires AdamW and valid noise ratio",
        )
        require(
            args.projection_lr is None or not args.no_spatial,
            "Projection LR requires spatial conditioning",
        )

    def attach(self, bank, caption, device="cuda"):
        a = self.args
        require(caption == PROMPT, "DiT tail requires the short prompt cache")
        positions = bank["text_positions"]
        require(
            positions.any() and not (positions & bank["img_mask"][:, :-GUIDE_SLOTS]).any(),
            "Invalid text span",
        )
        self.positions = positions.to(device)
        self.generator = torch.Generator(device=device)
        net = QwenImage21Transformer2DModel.from_pretrained(
            a.model, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
        )
        params = configure_tail(net, not a.no_spatial)
        settings = dict(
            tune="tail",
            blocks=tail_indices(net),
            spatial=not a.no_spatial,
            prompt=PROMPT,
            text_noise=a.text_noise,
            text_rng="1000000000 + seed*10000000 + zero_based_step",
        )
        if a.projection_lr is not None:
            settings["projection_lr"] = a.projection_lr
        if a.pattern:
            settings.update(pattern=a.pattern, stream="mixed-prefix-v1")
        if a.storage == "compact" or (a.storage is None and a.pattern):
            self.base = reference(params)
            settings.update(storage="compact")
        return net.to(device).train(), params, settings

    def condition(self, batch, seed):
        if self.args.text_noise:
            batch[2] = perturb_text(
                batch[2],
                self.positions,
                self.args.text_noise,
                self.generator.manual_seed(1_000_000_000 + seed),
            )
        return batch

    def prepare(self, flow, batch, trainable):
        # The spatial hook uses eager execution. Inspect gradients once, before the first update.
        def check():
            require(all(p.grad is not None for p in trainable), "Missing tail gradient")
            if not self.args.no_spatial:
                require(flow.model.lfp_projection.weight.grad.norm().item() > 0, "Missing mask gradient")

        return check

    @staticmethod
    def save(net, params, path, base, config):
        save_tail(params, path)
        return None


class Compact:
    filename = DELTA
    restore_from_export = None

    @staticmethod
    def save(net, params, path, base, config):
        master = cpu_weights(params)
        save_delta(master, base, path, config["initial"])
        return master


ADAPTERS = {"lora": LoRA, "tail": Tail}
INFERENCE = {**ADAPTERS, "tokens": Tokens, "qwen": Inference}


def storage(config):
    return Compact if config.get("storage") == "compact" else ADAPTERS[config.get("tune", "lora")]


def restore_weights(folder, state, params, receipt):
    codec = storage(state["config"])
    artifact = folder / codec.filename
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
