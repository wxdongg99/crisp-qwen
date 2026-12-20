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

ROOT = Path(__file__).resolve().parents[1]


def default_path(relative):
    """Resolve CLI defaults outside the repo without changing historical root-relative receipts."""
    return relative if Path.cwd() == ROOT else str(ROOT / relative)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def indexed_images(folder):
    """Index numeric filenames once, refusing ambiguous JPG/PNG pairs."""
    paths = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            require(path.stem.isdecimal(), f"Expected a numeric image ID: {path}")
            key = int(path.stem)
            require(key not in paths, f"Repeated image ID {key} in {folder}")
            paths[key] = path
    return dict(sorted(paths.items()))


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
def atomic_target(path):
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, rows):
    with atomic_target(path) as tmp, tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def atomic_text(path, text):
    with atomic_target(path) as tmp:
        tmp.write_text(text, encoding="utf-8")


def atomic_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2))


@contextmanager
def staged_dir(dest, *, create=True):
    """Publish only a complete new directory on the same filesystem."""
    from tempfile import TemporaryDirectory

    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as work:
        stage = Path(work) / dest.name
        if create:
            stage.mkdir()
        yield stage
        stage.rename(dest)


@contextmanager
def locked(path, *, wait=False):
    import fcntl

    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def add_worker_selection(parser):
    """Divide one shared queue or assign a protocol seed to a separate machine."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", type=int, choices=(0, 1), help="Preferred half of a shared work queue")
    group.add_argument("--seed", type=int, help="Only run jobs for this seed from the frozen protocol")


def run_queue(jobs, worker, locks, key, run, *, seed=None):
    """Keep lock names stable. A single-seed assignment must not silently skip a busy job."""
    from contextlib import ExitStack

    if seed is not None:
        require(worker is None, "Choose a worker or a seed")
        order = [job for job in jobs if job[-1] == seed]
        require(order, f"Seed {seed} absent from the evaluation protocol")
    else:
        require(worker in (0, 1), "Missing worker")
        order = jobs[worker::2] + jobs[1 - worker :: 2]
    for job in order:
        with ExitStack() as stack:
            try:
                stack.enter_context(locked(locks / key(*job)))
            except BlockingIOError:
                if seed is not None:
                    raise
                continue
            run(*job)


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
