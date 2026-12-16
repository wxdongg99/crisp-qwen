"""Compatibility entry point for the frozen pilot protocol."""

from typing import TYPE_CHECKING

from legacy.zju_localization_probe import (
    PRIMARY,
    PROTOCOLS,
    evaluate,
    init,
    main,
    mask,
    pixel_hash,
    rgb,
    run,
    sha,
    tensor,
    test_data,
    training_data,
)

if TYPE_CHECKING:
    from unet_utils.loss import FocalLoss
    from unet_utils.model_unet import DiscriminativeSubNetwork

__all__ = [
    "run",
    "init",
    "evaluate",
    "mask",
    "rgb",
    "tensor",
    "training_data",
    "test_data",
    "PRIMARY",
    "PROTOCOLS",
    "DiscriminativeSubNetwork",
    "FocalLoss",
    "pixel_hash",
    "sha",
]


def __getattr__(name):
    """Keep the archived probe aliases without importing external CRISP modules for --help."""
    if name == "DiscriminativeSubNetwork":
        from unet_utils.model_unet import DiscriminativeSubNetwork

        return DiscriminativeSubNetwork
    if name == "FocalLoss":
        from unet_utils.loss import FocalLoss

        return FocalLoss
    raise AttributeError(name)


if __name__ == "__main__":
    main()
