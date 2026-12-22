"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from safetensors.torch import load_file

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require


from crisp_qwen.generation.adapters.base import canonical_lora
from crisp_qwen.generation.adapters.lora import LoRA


class SharedPrivateLoRA(LoRA):
    """Add one smaller fabric branch to the shared LoRA on each attention projection."""

    private_rank = 2

    def __init__(self, args):
        super().__init__(args)
        if getattr(args, "private_rank", None) is not None:
            self.private_rank = args.private_rank
        require(self.private_rank > 0, "Expected a positive private rank")
        require(
            args.pattern is None and args.optimizer == "adamw",
            "Use --name and shared AdamW for lora_routed",
        )

    def attach(self, bank, caption):
        from crisp_qwen.generation.adapters.compact import initial_sha
        from crisp_qwen.generation.adapters.private import PrivateAdapters

        net, shared, settings = super().attach(bank, caption)
        initial = initial_sha(shared)
        self.private = PrivateAdapters(net, shared, self.private_rank)
        require(initial == initial_sha(shared), "Shared initialization changed")
        settings.update(
            lora_initial=initial,
            private_rank=self.private_rank,
            private_alpha=self.private_rank,
            private_labels=list(self.private.banks),
        )
        return net, {**shared, **self.private.parameters()}, settings

    def bind_inputs(self, data, views, params, settings):
        labels = [r["key"].split("_", 1)[0] for r in views["rows"]]
        data.select_row = lambda i: self.private.select(labels[i])

    def prepare(self, flow, batch, trainable):
        flow.prepare(batch, [p for p in flow.model.parameters() if p.requires_grad], eager=self.eager)

    def after_backward(self):
        self.private.collect()

    @staticmethod
    def lora_parameters(params):
        from crisp_qwen.generation.adapters.private import factors

        return factors(params, "default")

    @staticmethod
    def check_steps(state, history):
        from crisp_qwen.generation.adapters.private import check_steps

        check_steps(state, history)

    @classmethod
    def save(cls, net, params, path, base, config):
        from crisp_qwen.generation.adapters.private import matrices
        from crisp_qwen.data.zju.cohort_ids import CLASSES

        full = super().save(net, params, path, base, config)
        for label in CLASSES:
            private = {
                k.removeprefix("transformer."): v.bfloat16().contiguous()
                for k, v in matrices(full, label).items()
            }
            QwenImage21Pipeline.save_lora_weights(
                save_directory=str(path.parent / label),
                transformer_lora_layers=private,
                transformer_lora_adapter_metadata=net.peft_config["private"].to_dict(),
            )
            canonical_lora(path.parent / label / cls.filename)
        return full

    @classmethod
    def extra_receipt(cls, folder):
        from crisp_qwen.data.zju.cohort_ids import CLASSES

        return dict(private_sha={label: digest(folder / label / cls.filename) for label in CLASSES})

    @classmethod
    def verify_extra(cls, folder, receipt, state):
        from crisp_qwen.generation.adapters.private import matrices
        from crisp_qwen.data.zju.cohort_ids import CLASSES

        require(
            cls.extra_receipt(folder)["private_sha"] == receipt["private_sha"],
            "Private adapter hash mismatch",
        )
        for label in CLASSES:
            stored = load_file(str(folder / label / cls.filename))
            weights = matrices(state["trainable"], label)
            require(
                stored.keys() == weights.keys()
                and all(
                    v.dtype == torch.float32
                    and torch.isfinite(v).all()
                    and torch.equal(v.bfloat16(), stored[k])
                    for k, v in weights.items()
                ),
                "Invalid private export",
            )

    @classmethod
    def checkpoint(cls, folder, config):
        from crisp_qwen.data.zju.cohort_ids import CLASSES

        config, _, info = super().checkpoint(folder, config)
        receipt = read(folder / "validation.json")
        hashes = cls.extra_receipt(folder)["private_sha"]
        require(
            hashes == receipt.get("private_sha")
            and config["private_labels"] == list(CLASSES)
            and config["private_rank"] == config["private_alpha"]
            and 0 < config["private_rank"] < config["rank"],
            "Private adapter mismatch",
        )
        routes = {
            p: dict(checkpoint=str(folder / p), weight_sha=sha, step=receipt["step"])
            for p, sha in hashes.items()
        }
        return config, routes, dict(info, routes=routes, step=receipt["step"])

    @classmethod
    def load_for_inference(cls, pipe, spec):
        require(spec.weights and spec.routes, "Missing shared or private weights")
        require(
            digest(spec.weights / cls.filename) == read(spec.weights / "validation.json")["adapter_sha"],
            "Wrong shared weights",
        )
        pipe.load_lora_weights(str(spec.weights), adapter_name="shared", local_files_only=True)
        loaded = set()

        def switch(target):
            require(target in spec.routes, "No private LoRA for this target")
            if target not in loaded:
                route = spec.routes[target]
                folder = Path(route["checkpoint"])
                require(digest(folder / cls.filename) == route["weight_sha"], "Changed private adapter")
                pipe.load_lora_weights(str(folder), adapter_name=target, local_files_only=True)
                loaded.add(target)
            names = ["shared", target]
            pipe.set_adapters(names)
            require(pipe.get_active_adapters() == names, "Wrong active LoRA pair")
            pipe.transformer.eval()

        return switch
