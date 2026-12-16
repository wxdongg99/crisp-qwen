"""Single boundary for non-public APIs in the diffusers revision pinned in requirements.txt."""

try:
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21KVCache,
    )
    from diffusers.models.transformers.transformer_qwenimage21 import (
        _qwenimage21_prefix_segments as prefix_segments,
    )
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_shift, retrieve_timesteps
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
]
