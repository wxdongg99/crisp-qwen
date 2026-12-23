"""Single boundary for non-public APIs in the diffusers revision pinned in requirements.txt."""

from crisp_qwen.core.geometry import GRID, LATENT_CHANNELS, SIZE

try:
    # Private text/image segmentation. Recheck against an upstream forward on pin changes.
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21KVCache,
    )
    from diffusers.models.transformers.transformer_qwenimage21 import (
        _qwenimage21_prefix_segments as prefix_segments,
    )
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps

    # Private PEFT metadata layout. tests/test_qwen_contracts.py exercises the pinned API.
    from diffusers.training_utils import _collate_lora_metadata as collate_lora_metadata
except ImportError as exc:
    raise ImportError(
        "Qwen-Image-2.1 API mismatch. Install the diffusers pin in requirements.txt "
        "and run tests.test_qwen_contracts with the Qwen interpreter."
    ) from exc

__all__ = [
    "QwenImage21KVCache",
    "prefix_segments",
    "calculate_shift",
    "retrieve_timesteps",
    "collate_lora_metadata",
    "pack_latents",
    "unpack_latents",
    "prompt_ids",
    "execution_device",
]


def pack_latents(pipe, latents):
    return pipe._pack_latents(latents, len(latents), LATENT_CHANNELS, GRID, GRID)


def unpack_latents(pipe, latents):
    return pipe._unpack_latents(latents, SIZE, SIZE, pipe.vae_scale_factor)


def prompt_ids(pipe, tokens):
    return tokens.input_ids[0, pipe._drop_idx :], pipe._img_token_id


def execution_device(pipe):
    return pipe._execution_device
