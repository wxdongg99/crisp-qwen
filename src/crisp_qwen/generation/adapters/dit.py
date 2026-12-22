"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

import math
from pathlib import Path

import torch
from diffusers import QwenImage21Transformer2DModel

from crisp_qwen.core.io import require
from crisp_qwen.generation.qwen.routes import route_info
from crisp_qwen.generation.adapters.compact import linear_matrix, reference
from crisp_qwen.core.geometry import GUIDE_SLOTS, TAIL_COUNT
from crisp_qwen.generation.qwen.condition import PROMPT
from crisp_qwen.generation.adapters.tail import (
    WEIGHTS,
    TailLoader,
    configure_tail,
    load_tail,
    perturb_text,
    save_tail,
    tail_indices,
)


from crisp_qwen.generation.adapters.base import Inference, TailOptions


class Tail(Inference):
    eager = True

    @staticmethod
    def global_context():
        # Even a tail without LFP mixes FP32 trainable blocks and a BF16 base.
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)

    @staticmethod
    def needs_coverage(config):
        # The saved flag describes the learned projection, not the sampler.
        return config["spatial"]

    @classmethod
    def checkpoint(cls, folder, config):
        config, route = route_info(folder, config.get("pattern"))
        return config, {None: route}, route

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
    def audit_weights(config, state, exported, receipt):
        groups = state["optimizer"]["param_groups"]
        compact = config.get("storage") == "compact"
        layers = state["trainable"] if compact else exported
        require(
            len(config["blocks"]) == TAIL_COUNT and config["optimizer"] == "AdamW",
            "Unexpected trainable blocks or optimizer",
        )
        if compact:
            require(layers.keys() == exported.keys(), "Wrong compact export keys")
            require(
                all(torch.equal(x, layers[k]) for k, x in exported.items() if not linear_matrix(k)),
                "Compact nonmatrix weights differ",
            )
        else:
            require(state["trainable"] is None, "Full tail duplicated in optimizer state")
        projection = "lfp_projection.weight"
        require((projection in layers) == config["spatial"], "Unexpected projection presence")
        if config["spatial"]:
            require(
                math.isclose(
                    layers[projection].square().mean().sqrt().item(),
                    receipt["projection_rms"],
                    rel_tol=1e-5,
                ),
                "Projection RMS mismatch",
            )
        require(
            all(
                k == projection
                or k.startswith(tuple(f"transformer_blocks.{i}." for i in config["blocks"]))
                for k in layers
            ),
            "Unexpected trainable layer",
        )
        require(
            len(layers) == len(state["optimizer"]["state"]) == 9 * TAIL_COUNT + int(config["spatial"]),
            "Wrong tail or optimizer tensor count",
        )
        for block in config["blocks"]:
            prefix = f"transformer_blocks.{block}."
            require(len([k for k in layers if k.startswith(prefix)]) == 9, "Incomplete trainable block")
        require(
            sorted(tuple(p.shape) for p in layers.values())
            == sorted(tuple(s["exp_avg"].shape) for s in state["optimizer"]["state"].values()),
            "Optimizer moment shapes differ from weights",
        )
        require(
            all(p.dtype == torch.float32 and p.isfinite().all() for p in layers.values()),
            "Invalid tail precision or values",
        )
        expected = [(config["lr"], len(layers))]
        if "projection_lr" in config:
            expected = [(config["lr"], len(layers) - 1), (config["projection_lr"], 1)]
        require(
            [(g["lr"], len(g["params"])) for g in groups] == expected, "Incorrect tail learning rates"
        )

    @staticmethod
    def save(net, params, path, base, config):
        save_tail(params, path)
        return None
