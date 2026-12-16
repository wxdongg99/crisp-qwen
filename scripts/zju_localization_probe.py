"""Compatibility entry point for the frozen pilot protocol."""

from legacy.zju_localization_probe import (
    PRIMARY,
    PROTOCOLS,
    DiscriminativeSubNetwork,
    FocalLoss,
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

if __name__ == "__main__":
    main()
