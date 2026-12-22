"""Exact weights and outputs shared by native and fixed-protocol evaluators."""

import hashlib
import numpy as np
from crisp_qwen.core.io import atomic_target


def signature(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def save_array(path, values):
    with atomic_target(path) as temp, temp.open("wb") as file:
        np.save(file, values, allow_pickle=False)
