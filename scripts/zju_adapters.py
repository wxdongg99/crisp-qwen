"""Flow-training policies. Exports are also the deployment contracts used by the renderer."""

import json
import math
import struct
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from qwen_compat import collate_lora_metadata
from zju_common import digest, read, require
from zju_routes import route_info
from zju_compact import DELTA, linear_matrix, reference, save_delta
from zju_flow import model_with_lora
from zju_protocol import GUIDE_SLOTS, TAIL_COUNT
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


class Tokens(Inference):
    @classmethod
    def checkpoint(cls, folder, config):
        return config, None, dict(tokens=str(folder), adapter=None, weight_sha=digest(folder))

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
        from zju_compact import initial_sha
        from zju_private import PrivateAdapters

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
        from zju_private import factors

        return factors(params, "default")

    @staticmethod
    def check_steps(state, history):
        from zju_private import check_steps

        check_steps(state, history)

    @classmethod
    def save(cls, net, params, path, base, config):
        from zju_private import matrices
        from zju_protocol import CLASSES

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
        from zju_protocol import CLASSES

        return dict(private_sha={label: digest(folder / label / cls.filename) for label in CLASSES})

    @classmethod
    def verify_extra(cls, folder, receipt, state):
        from zju_private import matrices
        from zju_protocol import CLASSES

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
        from zju_protocol import CLASSES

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
        from zju_compact import initial_sha
        from zju_joint import LivePrompt
        from zju_vae import resolve_vae, pipeline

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
        from zju_joint import PREFIX

        return {k: p for k, p in params.items() if not k.startswith(PREFIX)}

    @classmethod
    def save(cls, net, params, path, base, config):
        from zju_joint import write_tokens

        full = super().save(net, params, path, base, config)
        write_tokens(path.parent, full, config["fabric_token_id"])
        return full

    @staticmethod
    def check_steps(state, history):
        from zju_joint import check_steps

        check_steps(state, history)

    @staticmethod
    def extra_receipt(folder):
        from zju_joint import TOKENS

        return dict(token_sha=digest(folder / TOKENS))

    @staticmethod
    def verify_extra(folder, receipt, state):
        from zju_joint import check_tokens

        check_tokens(folder, receipt, state["trainable"])

    @classmethod
    def audit_weights(cls, config, state, exported, receipt):
        from zju_joint import PREFIX
        from zju_protocol import CLASSES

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
        from zju_joint import check_tokens

        config, routes, info = super().checkpoint(folder, config)
        receipt = read(folder / "validation.json")
        check_tokens(folder, receipt)
        return config, routes, dict(info, token_sha=receipt["token_sha"])

    @staticmethod
    def text_hook(pipe, spec):
        from zju_joint import check_tokens

        path = check_tokens(spec.weights, read(spec.weights / "validation.json"))
        hook = FabricTokens(pipe, path)
        require(hook.token_id == spec.config["fabric_token_id"], "Token ID changed")
        return hook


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


class Compact(Inference):
    filename = DELTA
    restore_from_export = None

    @staticmethod
    def save(net, params, path, base, config):
        master = cpu_weights(params)
        save_delta(master, base, path, config["initial"])
        return master


ADAPTERS = {"lora": LoRA, "lora_routed": SharedPrivateLoRA, "tail": Tail, "lora_tokens": TokenLoRA}
INFERENCE = {**ADAPTERS, "tokens": Tokens, "qwen": Inference}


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
