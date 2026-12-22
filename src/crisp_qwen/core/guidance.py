"""Classifier-free guidance settings."""

import math


def guidance_kwargs(scale, negative):
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("Expected finite true CFG >= 1")
    options = {"true_cfg_scale": scale}
    if scale > 1:
        # Qwen 2.1 requires an explicit negative branch to enable CFG.
        options["negative_prompt"] = "" if negative is None else negative
    return options
