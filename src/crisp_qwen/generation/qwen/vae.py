"""Resolve the complete local Qwen VAE, including the encoder. No download or fallback."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from crisp_qwen.core.io import default_path, require
from crisp_qwen.core.hashing import digest

DEFAULT = "texture-fix"
FIX_REPO = "texture-fix-vae-for-qwen-image-2.1"
FIX_SHA = "9c4a3e6b970fe82e99fae227b70529646427333c4378a51b2e853c93f492a6a8"
FILE = "diffusion_pytorch_model.safetensors"


def default_model():
    return os.environ.get("QWEN_MODEL", default_path("models/Qwen-Image-2.1"))


def add_vae(parser):
    parser.add_argument(
        "--vae",
        choices=(DEFAULT, "original"),
        default=DEFAULT,
        help="Complete local VAE. Use original for stock ablations or historical runs.",
    )


@dataclass(frozen=True)
class VAE:
    path: Path
    identity: dict

    def load(self, dtype=None):
        from diffusers import AutoencoderKLQwenImage21

        vae = AutoencoderKLQwenImage21.from_pretrained(
            str(self.path), local_files_only=True, **({"torch_dtype": dtype} if dtype is not None else {})
        )
        return vae.requires_grad_(False).eval()

    def check_cache(self, meta):
        if "vae" not in meta:
            require(
                self.identity["kind"] == "original",
                "Untagged historical cache. Rebuild with Texture-Fix or pass --vae original.",
            )
        else:
            require(json.loads(meta["vae"]) == self.identity, "VAE cache mismatch")


def resolve_vae(model, kind=DEFAULT):
    require(kind in (DEFAULT, "original"), "Unsupported VAE")
    original = Path(model) / "vae"
    path = (
        original
        if kind == "original"
        else Path(os.environ.get("TEXTURE_FIX_VAE", default_path("models/" + FIX_REPO)))
    )
    if not (path / FILE).is_file():
        raise FileNotFoundError(f"Missing {kind} VAE at {path}. See docs/MODEL.md. No fallback.")
    config = digest(path / "config.json")
    weights = digest(path / FILE)
    if kind == DEFAULT:
        require(weights == FIX_SHA, "Unverified Texture-Fix weights")
        require(
            config == digest(original / "config.json"), "VAE config differs from the tested Qwen layout"
        )
    return VAE(path, dict(kind=kind, weights_sha=weights, config_sha=config))


def pipeline(cls, model, vae, dtype, **kwargs):
    return cls.from_pretrained(
        model, vae=vae.load(dtype), torch_dtype=dtype, local_files_only=True, **kwargs
    )
