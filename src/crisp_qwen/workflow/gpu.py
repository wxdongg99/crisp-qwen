"""CUDA-free admission and launch reservations, including simultaneous controllers."""

import os
import fcntl
import subprocess
import tempfile
from pathlib import Path

from crisp_qwen.core.io import locked, read, require

BASE = {"train": 20480, "render": 20480, "cache": 20480, "loc": 8192, "cls": 4096}


class Busy(RuntimeError):
    """No selected GPU has enough free memory. Other categories would fail for the same reason."""


def kind(stage, key):
    if stage != "eval":
        return stage
    for task in ("cls", "loc"):
        if task in key.split("-"):
            return task
    return stage


def available():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            capture_output=True,
            check=True,
            timeout=12,
        )
        return {
            str(int(gpu)): int(mib)
            for gpu, mib in (line.split(",") for line in result.stdout.splitlines())
        }
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise RuntimeError(f"Cannot determine free GPU memory via nvidia-smi: {e}") from e


class Admission:
    def __init__(self, state):
        self.dir = Path(tempfile.gettempdir()) / f"crisp-qwen-{os.getuid()}"
        self.peaks = {}
        self.handles = {}
        for path in state.glob("*.json"):
            if path.name not in ("classifier.json", "detector.json"):
                allocation = read(path).get("gpu", {})
                if allocation:
                    self.learn(allocation)

    def learn(self, info):
        task = info["kind"]
        self.peaks[task] = max(self.peaks.get(task, 0), info.get("peak_mib", 0))

    def reserve(self, gpu, task):
        need = max(BASE.get(task, 4096), int(self.peaks.get(task, 0) * 1.10))
        self.dir.mkdir(mode=0o700, exist_ok=True)
        require(
            not self.dir.is_symlink() and self.dir.stat().st_uid == os.getuid(),
            "Unsafe GPU lock directory",
        )
        with locked(self.dir / f"{gpu}.lock", wait=True):
            free = available()
            require(gpu in free, f"Unknown GPU {gpu}. Available MiB {free}")
            # Include outstanding reservations even before a child has initialized CUDA.
            reserved = 0
            for p in self.dir.glob(f"{gpu}.*.mib"):
                try:
                    with p.open() as claim:
                        try:
                            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            reserved += int(claim.read())
                        else:
                            p.unlink(missing_ok=True)
                except FileNotFoundError:
                    continue
            self.status = (
                f"GPU {gpu} needs {need} MiB for {task}. Free MiB {free}, reserved {reserved} MiB"
            )
            if free[gpu] - reserved < need:
                return None
            path = self.dir / f"{gpu}.{os.getpid()}.mib"
            f = path.open("x")
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(str(need))
            f.flush()
            self.handles[path] = f
            return path, dict(device=gpu, kind=task, requested_mib=need, free_mib=free[gpu])

    def release(self, path):
        path.unlink(missing_ok=True)
        self.handles.pop(path).close()

    def complete(self, info, outputs):
        peaks = [info.get("peak_mib", 0)]
        for path in outputs:
            if path.is_dir():
                for name in ("result.json", "validation.json"):
                    for result in path.rglob(name):
                        peak = read(result).get("peak_mib", 0)
                        if isinstance(peak, (int, float)):
                            peaks.append(peak)
        info["peak_mib"] = max(peaks, default=0)
        self.learn(info)
