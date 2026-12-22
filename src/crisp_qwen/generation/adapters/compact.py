"""Small inference exports for the two-block Qwen adapter. Never used for optimizer resume."""

import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require

DELTA = "tail_delta.safetensors"
FORMAT = "qwen-tail-bf16-difference-v1"


def initial_sha(params):
    h = hashlib.sha256()
    for param in params.values():
        h.update(param.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def linear_matrix(key):
    # Only these bias-free Linear weights are rounded by BF16 autocast.
    return key.endswith(
        (
            ".attn.to_q.weight",
            ".attn.to_k.weight",
            ".attn.to_v.weight",
            ".attn.to_out.0.weight",
            ".img_mlp.proj.weight",
            ".img_mlp.gate_layer.weight",
            ".img_mlp.out.weight",
        )
    )


def reference(params):
    """Take one CPU reference before the first update or checkpoint load."""
    return {
        k: p.detach().to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
        for k, p in params.items()
        if linear_matrix(k)
    }


def pack(value, base):
    # Subtract BF16 bit patterns modulo 2^16. Zigzag small signed changes, then
    # store low and high bytes separately. No floating point subtraction.
    a, b = (v.view(torch.int16).numpy() for v in (value, base))
    delta = a - b
    packed = ((delta << 1) ^ (delta >> 15)).view(np.uint16)
    planes = packed.astype("<u2", copy=False).view(np.uint8).reshape(-1, 2).T.copy()
    return torch.from_numpy(np.frombuffer(bytearray(zlib.compress(planes, 1)), dtype=np.uint8))


def unpack(blob, base):
    require(blob.dtype == torch.uint8 and blob.ndim == 1, "Invalid delta tensor")
    limit = base.numel() * 2
    codec = zlib.decompressobj()
    raw = codec.decompress(blob.numpy(), limit + 1)
    require(len(raw) == limit and codec.eof and not codec.unused_data, "Invalid delta size")
    planes = np.frombuffer(raw, np.uint8).reshape(2, -1)
    packed = planes.T.copy().view("<u2").reshape(base.shape).astype(np.uint16, copy=False)
    delta = (packed >> 1).astype(np.int16) ^ -(packed & 1).astype(np.int16)
    restored = delta + base.view(torch.int16).numpy()
    return torch.from_numpy(restored).view(torch.bfloat16)


def save_delta(tensors, base, path, initial):
    require(set(base) == {k for k in tensors if linear_matrix(k)}, "Invalid base reference")

    def encode(item):
        key, tensor = item
        require(
            tensor.device.type == "cpu" and tensor.dtype == torch.float32 and tensor.isfinite().all(), key
        )
        if key not in base:
            return key, tensor.contiguous()
        target = tensor.bfloat16().contiguous()
        blob = pack(target, base[key])
        require(torch.equal(unpack(blob, base[key]).view(torch.int16), target.view(torch.int16)), key)
        return key, blob

    with ThreadPoolExecutor(max_workers=3) as pool:
        encoded = dict(pool.map(encode, tensors.items()))
    save_file(encoded, str(path), metadata={"format": FORMAT, "initial": initial})


@torch.no_grad()
def load_delta(params, base, path, expected_sha, initial):
    require(digest(path) == expected_sha, "Changed inference delta")
    with safe_open(path, framework="pt", device="cpu") as f:
        require(f.metadata() == {"format": FORMAT, "initial": initial}, "Different base or format")
        require(set(f.keys()) == params.keys(), "Incomplete tail delta")
        for key, param in params.items():
            value = f.get_tensor(key)
            if key in base:
                value = unpack(value, base[key])
            else:
                require(value.dtype == torch.float32, key)
            require(value.shape == param.shape and value.isfinite().all(), key)
            param.copy_(value)


def retire_previous(root, previous, current, run_id):
    """Only retire a previous rolling state owned by the same compact run after publication."""
    from crisp_qwen.core.io import read

    if previous is None or previous == current:
        return
    require(previous.parent == root and not previous.is_symlink(), "Invalid previous checkpoint")
    require((root / "latest").read_text().strip() == current.name, "Snapshot not published")
    for folder in (previous, current):
        meta = read(folder / "validation.json")
        require(meta["run_id"] == run_id and folder.name == f"step-{meta['step']:05}", "Run mismatch")
        require((folder / DELTA).is_file(), "Missing inference export")
    old = previous / "resume.pt"
    require(
        old.is_file() and not old.is_symlink() and (current / "resume.pt").is_file(), "Unsafe rotation"
    )
    old.unlink()
