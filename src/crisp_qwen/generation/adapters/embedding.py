"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

import torch
from diffusers import QwenImage21Pipeline

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require
from crisp_qwen.generation.adapters.tokens import FabricTokens


from crisp_qwen.generation.adapters.base import Inference
from crisp_qwen.generation.adapters.lora import LoRA


class Tokens(Inference):
    @classmethod
    def checkpoint(cls, folder, config):
        return config, None, dict(tokens=str(folder), adapter=None, weight_sha=digest(folder))

    @staticmethod
    def text_hook(pipe, spec):
        return FabricTokens(pipe, spec.weights)


class TokenLoRA(LoRA):
    """One shared rank-8 LoRA and four independent Qwen3-VL input embeddings."""

    def __init__(self, args):
        super().__init__(args)
        require(
            args.pattern is None and args.optimizer == "adamw" and not args.eager,
            "Use --name with shared AdamW and CUDA graphs for lora_tokens",
        )
        self.root = args.root
        self.vae = args.vae

    def bind_inputs(self, data, views, params, settings):
        from crisp_qwen.generation.adapters.compact import initial_sha
        from crisp_qwen.generation.adapters.joint import LivePrompt
        from crisp_qwen.generation.qwen.vae import resolve_vae, pipeline

        device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        pipe = pipeline(
            QwenImage21Pipeline,
            self.args.model,
            resolve_vae(self.args.model, self.vae),
            torch.bfloat16,
            transformer=None,
        )
        pipe.text_encoder.to(device).eval().requires_grad_(False)
        self.live = LivePrompt(pipe, device, views, self.root / "inputs/views.npz", data.bank)
        data.prompt_encoder = self.live
        settings.update(
            lora_initial=initial_sha(params),
            fabric_token_id=self.live.tokens.token_id,
            token_dim=self.live.tokens.initial.numel(),
            token_init_sha=initial_sha(self.live.parameters()),
        )
        params.update(self.live.parameters())

    def prepare(self, flow, batch, trainable):
        flow.prepare(batch, [p for p in flow.model.parameters() if p.requires_grad])

    @staticmethod
    def lora_parameters(params):
        from crisp_qwen.generation.adapters.joint import PREFIX

        return {k: p for k, p in params.items() if not k.startswith(PREFIX)}

    @classmethod
    def save(cls, net, params, path, base, config):
        from crisp_qwen.generation.adapters.joint import write_tokens

        full = super().save(net, params, path, base, config)
        write_tokens(path.parent, full, config["fabric_token_id"])
        return full

    @staticmethod
    def check_steps(state, history):
        from crisp_qwen.generation.adapters.joint import check_steps

        check_steps(state, history)

    @staticmethod
    def extra_receipt(folder):
        from crisp_qwen.generation.adapters.joint import TOKENS

        return dict(token_sha=digest(folder / TOKENS))

    @staticmethod
    def verify_extra(folder, receipt, state):
        from crisp_qwen.generation.adapters.joint import check_tokens

        check_tokens(folder, receipt, state["trainable"])

    @classmethod
    def audit_weights(cls, config, state, exported, receipt):
        from crisp_qwen.generation.adapters.joint import PREFIX
        from crisp_qwen.data.zju.cohort_ids import CLASSES

        super().audit_weights(config, state, exported, receipt)
        weights = state["trainable"]
        require(
            all(
                weights[PREFIX + k].shape == (config["token_dim"],)
                and weights[PREFIX + k].dtype == torch.float32
                and torch.isfinite(weights[PREFIX + k]).all()
                for k in CLASSES
            ),
            "Bad learned tokens",
        )

    @classmethod
    def checkpoint(cls, folder, config):
        from crisp_qwen.generation.adapters.joint import check_tokens

        config, routes, info = super().checkpoint(folder, config)
        receipt = read(folder / "validation.json")
        check_tokens(folder, receipt)
        return config, routes, dict(info, token_sha=receipt["token_sha"])

    @staticmethod
    def text_hook(pipe, spec):
        from crisp_qwen.generation.adapters.joint import check_tokens

        path = check_tokens(spec.weights, read(spec.weights / "validation.json"))
        hook = FabricTokens(pipe, path)
        require(hook.token_id == spec.config["fabric_token_id"], "Token ID changed")
        return hook
