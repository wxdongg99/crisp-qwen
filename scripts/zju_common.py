"""Shared I/O and reproducibility helpers. Importing this module never initializes CUDA."""

import base64
import csv
import hashlib
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_bytes(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def data_url(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@contextmanager
def _atomic_target(path):
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, rows):
    with _atomic_target(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def atomic_save(obj, path):
    import torch

    with _atomic_target(path) as tmp:
        torch.save(obj, tmp)


def deterministic():
    import torch

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def guidance_kwargs(scale, negative):
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("Expected finite true CFG >= 1")
    options = {"true_cfg_scale": scale}
    if scale > 1:
        # Qwen 2.1 requires an explicit negative branch to enable CFG.
        options["negative_prompt"] = "" if negative is None else negative
    return options


def pixel_ap(gt, scores):
    import numpy as np

    # Cumulative precision at the end of each tied score block, weighted by recall gain.
    order = np.argsort(scores.ravel())[::-1]
    sorted_scores = scores.ravel()[order]
    end = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    positives = gt.ravel()[order].cumsum()[end]
    return float(np.sum(np.diff(positives, prepend=0) * (positives / (end + 1))) / positives[-1])
