"""Causal BA geometry for each stored checkpoint, without forming a dense update matrix."""

import argparse
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_probe import PROJECTIONS
from research.t2i.train_t2i_mask import WEIGHTS

WIDTHS = (50, 100, 200)


def matrices(file):
    from safetensors import safe_open

    keys = [f"transformer.transformer_blocks.{i}.attn.{k}" for i in range(32) for k in PROJECTIONS]
    with safe_open(str(file), framework="pt", device="cpu") as f:
        require(len(f.keys()) == 256, "Wrong rank-4 adapter")
        a, b = [
            np.stack([f.get_tensor(k + f".lora_{key}.weight").float().numpy() for k in keys])
            for key in "AB"
        ]
    require(a.shape == b.transpose(0, 2, 1).shape == (128, 4, 4096), "Wrong factor shapes")
    return a.astype(float), b.astype(float)


def spectral(factors):
    """Nonzero squared singular values of BA; entropy uses the energy weights."""
    a, b = factors
    ra = np.linalg.qr(a.transpose(0, 2, 1), mode="r")
    rb = np.linalg.qr(b, mode="r")
    lam = np.linalg.svd(rb @ ra.transpose(0, 2, 1), compute_uv=False) ** 2
    energy = lam.sum(1)
    require((energy > 0).all(), "Zero LoRA")
    p = lam / energy[:, None]
    return np.exp(-(p * np.log(p.clip(1e-32))).sum(1)), energy


def dot(x, y):
    if x is None or y is None:
        return 0.0
    a, b = x
    c, d = y
    return float(((a @ c.transpose(0, 2, 1)) * (b.transpose(0, 2, 1) @ d)).sum())


def direction(x, y, z):
    """Cosine between BA(y)-BA(x) and BA(z)-BA(y), concatenating all projections."""
    xx, yy, zz = dot(x, x), dot(y, y), dot(z, z)
    xy, yz, xz = dot(x, y), dot(y, z), dot(x, z)
    m, n = xx + yy - 2 * xy, yy + zz - 2 * yz
    require(m > 0 and n > 0, "Zero change between snapshots")
    return float(np.clip((yz - yy - xz + xy) / np.sqrt(m * n), -1, 1)), float(np.sqrt(n))


def series(folder, weights):
    steps = sorted(map(int, weights))
    stride = steps[0]
    require(steps == list(range(stride, 1001, stride)) and stride in (10, 100), "Incomplete history")
    bank = {0: None}
    rows = []
    for s in steps:
        f = folder / str(s) / WEIGHTS
        require(digest(f) == weights[str(s)], "Changed LoRA")
        cur = bank[s] = matrices(f)
        rank, energy = spectral(cur)
        angles = {}
        for w in WIDTHS:
            if s - 2 * w in bank and s - w in bank:
                angles[str(w)] = direction(bank[s - 2 * w], bank[s - w], cur)
        rows.append(
            dict(
                step=s,
                sha=weights[str(s)],
                rank=rank.tolist(),
                norm=float(np.sqrt(energy.sum())),
                angles=angles,
            )
        )
        bank.pop(s - 400, None)
    return rows


def main(root, records, dest, shards, slot):
    import torch

    torch.set_num_threads(1)
    table = read(records)
    dest.mkdir(exist_ok=True, parents=True)
    for j, name in enumerate(sorted(table)):
        if j % shards != slot:
            continue
        f = dest / (name + ".json")
        if f.exists():
            require(read(f)["source"] == digest(records), "Changed input")
            continue
        values = series(root / "train" / name / "snapshots", table[name])
        atomic_json(f, dict(name=name, rows=values, source=digest(records), code=digest(Path(__file__))))
        print(name, len(values), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "records", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--slot", type=int, default=0)
    main(**vars(p.parse_args()))
