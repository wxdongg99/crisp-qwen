"""Project the shared 4 x 500 ZJU mask bank with the same CRISP VAE as training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from zju_common import digest
from zju_lfp import project
from zju_maskbank import validate_rotation, validate_source
from zju_protocol import DEFAULT_BANK, bank_plan


def build(a):
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest = a.data / "manifest.json"
    rows = json.loads(manifest.read_text())
    per = bank_plan(a.protocol)["ids_per_pattern"]
    validate_source(a.data, rows, per)
    if validate_rotation(rows, per) != "mixed":
        raise ValueError("Expected the shared LDM normal rotation")
    raw = np.stack(
        [np.asarray(Image.open(a.data / "pairs" / r["key"] / "mask.png").convert("L")) > 0 for r in rows]
    )
    tensor = torch.from_numpy(raw)[:, None].float()
    _, coverage, meta = project(tensor, a.config, a.checkpoint)
    views = json.loads(a.views.read_text())
    if any(views[k] != v for k, v in meta.items()):
        raise ValueError("LFP training and inference projectors differ")
    pixels = tensor.view(-1, 16, 16, 16, 16).sum((2, 4)).flatten(1)
    invalid = ((pixels * coverage).sum(1) == 0) | (coverage.mean(1) == 1)
    if invalid.any():
        raise ValueError(f"Invalid LFP maps at {invalid.nonzero().flatten().tolist()}")
    meta.update(manifest=digest(manifest), views=digest(a.views))
    tmp = a.output.with_suffix(".partial")
    with tmp.open("xb") as f:
        np.savez(f, coverage=coverage.numpy(), keys=[r["key"] for r in rows], meta=json.dumps(meta))
    tmp.rename(a.output)
    print(meta, coverage.shape, "verified", digest(a.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "views", "config", "checkpoint", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--protocol", type=Path, default=DEFAULT_BANK)
    build(p.parse_args())
