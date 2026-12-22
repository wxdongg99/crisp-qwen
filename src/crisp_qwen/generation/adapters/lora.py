"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from crisp_qwen.generation.qwen.compat import collate_lora_metadata
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require
from crisp_qwen.generation.qwen.flow import model_with_lora
from crisp_qwen.generation.qwen.condition import PROMPT


from crisp_qwen.generation.adapters.base import Inference, TrainOptions, cpu_weights, canonical_lora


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
            not (a.storage == "compact" or a.text_noise or a.no_spatial or a.projection_lr is not None),
            "Compact, spatial and noise options require a DiT tail",
        )

    @classmethod
    def load_for_inference(cls, pipe, spec):
        loaded = set()
        disabled = False

        def switch(target):
            nonlocal disabled
            if target == "qwen":
                if loaded and not disabled:
                    pipe.disable_lora()
                    disabled = True
                return
            if disabled:
                pipe.enable_lora()
                disabled = False
            if spec.routes:
                route = spec.routes[target]
                if target not in loaded:
                    folder = Path(route["checkpoint"])
                    require(
                        digest(folder / cls.filename) == route["weight_sha"], "Wrong LoRA for " + target
                    )
                    pipe.load_lora_weights(str(folder), adapter_name=target, local_files_only=True)
                    loaded.add(target)
                pipe.set_adapters(target)
                require(pipe.get_active_adapters() == [target], "Wrong pattern adapter")
            elif not loaded:
                pipe.load_lora_weights(str(spec.weights), local_files_only=True)
                loaded.add(target)
                require(len(pipe.get_active_adapters()) == 1, "Missing adapter")
            pipe.transformer.eval()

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
    def lora_parameters(params):
        return params

    @classmethod
    def audit_weights(cls, config, state, exported, receipt):
        groups = state["optimizer"]["param_groups"]
        layers = exported
        weights = cls.lora_parameters(state["trainable"])
        require(
            len(layers) == len(weights)
            and len(state["trainable"]) == config.get("trainable_tensors", 256),
            "Wrong LoRA tensor count",
        )
        for key, param in weights.items():
            require(
                torch.isfinite(param).all() and param.dtype == torch.float32,
                "Invalid LoRA precision or values",
            )
            require(param.count_nonzero(), "Empty LoRA parameter")
            deployment = layers["transformer." + key.replace(".default.weight", ".weight")]
            require(
                torch.equal(deployment, param.bfloat16()), "LoRA export differs from training weights"
            )
        require(len(groups) == 1 and groups[0]["lr"] == config["lr"], "Wrong LoRA learning rate")

    @classmethod
    def save(cls, net, params, path, base, config):
        layers = {k: v.detach().bfloat16().cpu() for k, v in get_peft_model_state_dict(net).items()}
        require(
            len(layers) == len(cls.lora_parameters(params))
            and all(v.isfinite().all() for v in layers.values()),
            "Invalid adapter",
        )
        QwenImage21Pipeline.save_lora_weights(
            save_directory=str(path.parent),
            transformer_lora_layers=layers,
            **collate_lora_metadata({"transformer": net}),
        )
        canonical_lora(path)
        exported = load_file(str(path))
        require(
            all(torch.equal(v, exported["transformer." + k]) for k, v in layers.items()),
            "Adapter export mismatch",
        )
        return cpu_weights(params)
