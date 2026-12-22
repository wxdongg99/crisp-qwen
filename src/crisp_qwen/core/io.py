"""Shared I/O and reproducibility helpers. Importing this module never initializes CUDA."""

import base64
import csv
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"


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
