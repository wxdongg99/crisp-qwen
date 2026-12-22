"""Hashes of files and arrays."""

import hashlib
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_bytes(array):
    return hashlib.sha256(array.tobytes()).hexdigest()
