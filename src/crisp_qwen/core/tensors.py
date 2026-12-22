"""Lazy tensor IO and determinism for runtime workers."""

import os
from crisp_qwen.core.io import atomic_target, require


def atomic_save(obj, path):
    import torch

    with atomic_target(path) as tmp:
        torch.save(obj, tmp)


def deterministic():
    import torch

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_features(path, bank, metadata):
    from safetensors.torch import save_file

    # Avoid temporary validity tensors the size of the entire text bank.
    contiguous = {k: v.contiguous() for k, v in bank.items()}
    check_bytes = 16 << 20
    for value in contiguous.values():
        for chunk in value.view(-1).split(check_bytes // value.element_size()):
            require(chunk.isfinite().all(), "Non-finite features")
    with atomic_target(path) as tmp:
        save_file(contiguous, str(tmp), metadata=metadata)
