"""Compact restart state for the pinned Qwen T2I training bucket sampler."""

import csv
import hashlib
import io
import json
import random
import struct
from itertools import islice

from crisp_qwen.core.io import atomic_target, require
from crisp_qwen.core.hashing import digest

SAMPLER = "shuffle.bin"
_MAGIC = b"QBS\x01"
_MT = struct.Struct("<625I")  # 624 MT19937 words and the cursor in Python Random v3.
_HASH = 32


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_shuffle(folder):
    file = folder / SAMPLER
    require(file.is_file(), f"Missing sampler state in {folder}")
    blob = file.read_bytes()
    body, checksum = blob[:-_HASH], blob[-_HASH:]
    require(
        body.startswith(_MAGIC)
        and len(body) > len(_MAGIC) + _MT.size
        and hashlib.sha256(body).digest() == checksum,
        "Invalid sampler checkpoint",
    )
    meta = json.loads(body[len(_MAGIC) + _MT.size :])
    return meta, (3, _MT.unpack_from(body, len(_MAGIC)), None)


class Shuffle:
    """Track the start of each epoch. Only optimizer steps count, never prefetched samples."""

    def __init__(self, identity):
        self.identity = identity
        self.sampler = None
        self.pending = None
        self.begin = None
        self.epoch = -1

    def wrap(self, base):
        cursor = self

        class TrainingSampler(base):
            def __init__(self, dataset, batch_size, drop_last=False, seed=None):
                super().__init__(dataset, batch_size, drop_last, seed)
                # The pinned trainer creates a separate non-dropping cache iterator.
                if drop_last:
                    require(
                        cursor.sampler is None and seed is not None and len(self) > 0,
                        "Expected one seeded training sampler",
                    )
                    cursor.sampler = self
                    cursor.layout = fingerprint(
                        [cursor.identity, seed, batch_size, self.bucket_indices, random.Random.VERSION]
                    )

            def __iter__(self):
                if self is not cursor.sampler:
                    yield from super().__iter__()
                    return
                cursor.epoch += 1
                cursor.begin = self.generator.getstate()
                offset = 0
                if cursor.pending:
                    offset, reset_cpu = cursor.pending
                    cursor.pending = None
                    if offset:
                        # Reopening a partial PyTorch DataLoader consumes one extra CPU base seed.
                        reset_cpu()
                yield from islice(super().__iter__(), offset, None)

        return TrainingSampler

    def save(self, folder, step, **extra):
        require(self.begin is not None and step > 0, "No active training epoch")
        epoch, offset = divmod(step, len(self.sampler))
        require(self.epoch == (step - 1) // len(self.sampler), "Sampler and training step disagree")
        state = self.begin if offset else self.sampler.generator.getstate()
        require(state[0] == 3 and state[2] is None, "Unsupported Python Random state")
        meta = dict(
            step=step, epoch=epoch, offset=offset, batches=len(self.sampler), layout=self.layout, **extra
        )
        body = _MAGIC + _MT.pack(*state[1]) + json.dumps(meta, separators=(",", ":")).encode()
        with atomic_target(folder / SAMPLER) as tmp:
            tmp.write_bytes(body + hashlib.sha256(body).digest())

    def legacy(self, step, reset_cpu):
        """Only for the audited historical dense replay, which predates shuffle.bin."""
        full, offset = divmod(step, len(self.sampler))
        require(self.epoch == -1, "Expected an unused sampler")
        for _ in range(full):
            require(len(list(self.sampler)) == len(self.sampler), "Incomplete legacy epoch")
        self.pending = offset, reset_cpu

    def restore(self, folder, step, reset_cpu):
        meta, state = read_shuffle(folder)
        epoch, offset = divmod(step, len(self.sampler))
        require(
            (meta["step"], meta["epoch"], meta["offset"], meta["batches"], meta["layout"])
            == (step, epoch, offset, len(self.sampler), self.layout),
            "Different sampler, dataset or checkpoint step",
        )
        self.sampler.generator.setstate(state)
        self.epoch = epoch - 1
        self.pending = offset, reset_cpu
        return meta


def latest(root):
    """Staging directories are hidden. A damaged published checkpoint must not rewind silently."""
    suffixes = (p.name.split("-", 1)[1] for p in root.glob("checkpoint-*"))
    return max((int(n) for n in suffixes if n.isdecimal()), default=0)


def runtime_rng():
    """Accelerate can log and suppress a failed RNG restore. Check the observable state."""
    import torch
    import numpy as np

    state = np.random.get_state()
    h = hashlib.sha256()
    h.update(repr((random.getstate(), state[0], state[2:])).encode())
    h.update(state[1].tobytes())
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_available():
        h.update(torch.cuda.get_rng_state().numpy().tobytes())
    return h.hexdigest()


def prefixes(root, names):
    return {k: [(root / k).stat().st_size, digest(root / k)] for k in names}


def history(root, logs, name):
    if name not in logs:
        return []
    n, sha = logs[name]
    with (root / name).open("rb") as f:
        data = f.read(n)
    require(hashlib.sha256(data).hexdigest() == sha, f"Changed training log: {name}")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf8"))))
    for row in rows:
        row["step"] = int(row["step"])
        if name == "alignment.csv":
            for key, text in row.items():
                if key not in ("group", "step"):
                    row[key] = None if text == "" else json.loads(text)
    return rows


def files(folder):
    items = {f.name: digest(f) for f in folder.iterdir() if f.is_file() and f.name != SAMPLER}
    required = {
        "optimizer.bin",
        "scheduler.bin",
        "random_states_0.pkl",
        "pytorch_lora_weights.safetensors",
    }
    require(required <= items.keys(), f"Incomplete T2I checkpoint: {folder}")
    return items


def seal(cursor, folder, step, logs, rng):
    cursor.save(folder, step, logs=logs, identity=cursor.identity, files=files(folder), rng=rng)


def verify_state(folder, step, identity):
    meta, _ = read_shuffle(folder)
    require(
        meta.get("identity") == identity and meta["step"] == step and meta.get("files") == files(folder),
        "Checkpoint files or run identity changed",
    )
    return meta
