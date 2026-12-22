"""Compare four independent ZJU adapters to one shared run at equal total update count."""

import json

from crisp_qwen.core.io import require
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.batches import matches

FIELDS = ("global", "foreground", "background")


def slots(metrics, pattern):
    rows = [r for r in metrics["records"] if matches(r, pattern)]
    result = {(r["key"], r["index"]): r for r in rows}
    require(len(result) == len(rows) > 0, "Missing or duplicate validation draws")
    return result


def history(path):
    return [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]


def check_cache_pair(first, second, first_sha, second_sha):
    """Allow a VAE metadata change only if every cached input and its provenance agree."""
    require(digest(first) == first_sha and digest(second) == second_sha, "Feature cache changed")
    if first_sha == second_sha:
        return "same_digest"
    import torch
    from safetensors import safe_open

    with safe_open(first, framework="pt") as a, safe_open(second, framework="pt") as b:
        meta_a, meta_b = a.metadata() or {}, b.metadata() or {}
        meta_a.pop("vae", None)
        meta_b.pop("vae", None)
        require(
            meta_a == meta_b and set(a.keys()) == set(b.keys()), "Incompatible cache metadata or keys"
        )
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            require(x.dtype == y.dtype and torch.equal(x, y), f"Different cached tensor {key}")
    return "identical_tensors"
