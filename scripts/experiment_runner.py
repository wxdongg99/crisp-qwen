"""Local process runner with stage barriers, isolated interpreters and signed outputs."""

import os
import hashlib
import shlex
import signal
import subprocess
import sys
import time
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from experiment_gpu import Admission, kind
from zju_common import ROOT, atomic_json, digest, read, require


def revision(repo, patterns):
    """Record commit and local edits. Also bind imported runtime modules outside Git checkouts."""
    repo = Path(repo)

    def git(*args):
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    commit = git("rev-parse", "HEAD") if (repo / ".git").exists() else None
    paths = sorted({p for pattern in patterns for p in repo.glob(pattern) if p.is_file()})
    checksum = hashlib.sha256()
    for path in paths:
        checksum.update(str(path.relative_to(repo)).encode() + b"\0" + digest(path).encode())
    status = git("status", "--porcelain", "--untracked-files=normal") if commit else None
    return dict(
        commit=commit, dirty=bool(status) if status is not None else None, source_sha=checksum.hexdigest()
    )


def revisions():
    info = {"qwen": revision(ROOT, ["scripts/**/*.py", "tools/experiment", "configs/**/*.json"])}
    if os.environ.get("CRISP_REPO"):
        info["crisp"] = revision(
            os.environ["CRISP_REPO"], ["train-*.py", "unet_utils/*.py", "ldm/data/dataset_paths.py"]
        )
    return info


@contextmanager
def shutdown_signals():
    """Defer termination until a new process is registered, including the Popen race window."""
    received = []

    def request(sig, frame):
        received.append(sig)

    def checkpoint():
        if received:
            raise SystemExit(128 + received[0])

    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    old = {}
    if threading.current_thread() is threading.main_thread():
        for sig in signals:
            old[sig] = signal.signal(sig, request)
    try:
        yield checkpoint
        checkpoint()
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def stop_groups(processes):
    """A dead group leader may still have DataLoader workers in its session."""

    def send(proc, sig):
        try:
            os.killpg(proc.pid, sig)
            return True
        except ProcessLookupError:
            return False

    for proc in processes:
        send(proc, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while processes and time.monotonic() < deadline:
        for proc in processes:
            proc.poll()
        if not any(send(proc, 0) for proc in processes):
            break
        time.sleep(0.05)
    for proc in processes:
        send(proc, signal.SIGKILL)
        proc.wait()


@dataclass(frozen=True)
class Job:
    key: str
    script: str
    args: tuple
    outputs: tuple
    runtime: str = "qwen"
    cpu: bool = False
    resume: Path = None

    def command(self, gpu):
        env = dict(
            os.environ,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES="" if self.cpu else str(gpu),
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        cwd = ROOT
        script = ROOT / "scripts" / self.script
        exe = env.get("QWEN_PYTHON", sys.executable)
        paths = [ROOT / "scripts", ROOT]
        if self.runtime != "qwen":
            exe = env.get("CRISP_PYTHON", "$CRISP_PYTHON")
            repo = Path(env.get("CRISP_REPO", "$CRISP_REPO"))
            if self.runtime == "lfp":
                cwd = Path(env.get("CRISP_RUN", "$CRISP_RUN"))
                paths = [repo, cwd, Path(env.get("TAMING_REPO", "$TAMING_REPO"))]
            elif self.runtime == "native":
                script = repo / self.script
                paths = [repo]
            else:
                paths.append(repo)
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        return [exe, "-B", str(script), *map(str, self.args)], cwd, env


def files(paths):
    """Sign immutable outputs, including the contents behind image symlinks."""
    result = {}
    for path in paths:
        entries = sorted(path.rglob("*")) if path.is_dir() else [path]
        n = 0
        for f in entries:
            if f.is_dir() or f.name.endswith(".lock"):
                continue
            result[str(f)] = digest(f)
            n += 1
        require(n, f"Missing outputs: {path}")
    return result


class Runner:
    def __init__(self, root, gpus, stages, dry, resume=False, *, wait=0):
        self.wait = wait * 60
        self.admission = Admission(root / "workflow")
        self.resume = resume
        self.root, self.gpus, self.stages, self.dry = root, gpus, stages, dry
        self.state = root / "workflow"

    def record(self, job):
        return self.state / (job.key + ".json")

    def pending(self, stage, job):
        path = self.record(job)
        if not self.dry and path.exists():
            saved = read(path)
            if "plan_sha" in saved:
                require(
                    saved["plan_sha"] == digest(self.root / "experiment.json"), "Changed experiment plan"
                )
            require(saved["files"] == files(job.outputs), f"Changed outputs of {job.key}")
            print("verified", job.key, flush=True)
            return False
        if stage not in self.stages:
            require(self.dry, f"Missing prerequisite {job.key}. Run stage {stage} first.")
            return False
        if not self.dry and (self.state / (job.key + ".log")).exists():
            require(self.resume, f"Interrupted job {job.key}. Add --resume to continue.")
        return True

    def complete(self, job, command, allocation=None):
        info = dict(command=command, script_sha=digest(Path(command[2])), files=files(job.outputs))
        if allocation:
            self.admission.complete(allocation, job.outputs)
            info["gpu"] = allocation
        plan = self.root / "experiment.json"
        if plan.is_file():
            info["plan_sha"] = digest(plan)
        atomic_json(self.record(job), info)

    def group(self, stage, jobs):
        """Wait for all children of a group before starting dependent work."""
        with shutdown_signals() as check:
            self._group(stage, jobs, check)

    def _group(self, stage, jobs, check):
        pending = [j for j in jobs if self.pending(stage, j)]
        running = {}
        leases = {}
        waiting = None
        try:
            while pending or running:
                for gpu in self.gpus:
                    check()
                    if not pending or gpu in running:
                        continue
                    job = pending[0]
                    if not (job.cpu or self.dry or stage == "data"):
                        lease = self.admission.reserve(gpu, kind(stage, job.key))
                        if not lease:
                            continue
                        leases[gpu] = lease
                    waiting = None
                    pending.pop(0)
                    cmd, cwd, env = job.command(gpu)
                    if job.resume and job.resume.exists():
                        require(self.resume or self.dry, f"Found partial {job.key}. Add --resume.")
                        cmd.append("--resume")
                    print(
                        f"[{stage}] {job.key} CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(cmd)}",
                        flush=True,
                    )
                    if self.dry:
                        continue
                    log = self.state / (job.key + ".log")
                    if log.exists():
                        log.rename(log.with_suffix(f".{time.time_ns()}.log"))
                    with log.open("x") as handle:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=cwd,
                            env=env,
                            stdout=handle,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    running[gpu] = (job, proc, log, cmd)
                if running:
                    time.sleep(0.2)
                elif pending and not self.dry:
                    if waiting is None:
                        waiting = time.monotonic()
                        print(self.admission.status, flush=True)
                    if time.monotonic() - waiting >= self.wait:
                        raise RuntimeError(
                            self.admission.status + ". Select another GPU or use --wait-for-gpu MINUTES."
                        )
                    time.sleep(min(1, self.wait))
                check()
                for gpu, (job, proc, log, cmd) in list(running.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    if code:
                        error = log.read_text(errors="replace")
                        reason = (
                            "GPU out of memory. Retry with --resume on a free GPU. "
                            if "out of memory" in error.lower() or "OutOfMemoryError" in error
                            else ""
                        )
                        raise RuntimeError(f"{reason}{job.key} exited {code}. See {log}\n{error[-1200:]}")
                    del running[gpu]
                    lease = leases.pop(gpu, None)
                    if lease:
                        lease[0].unlink(missing_ok=True)
                    self.complete(job, cmd, lease[1] if lease else None)
        finally:
            stop_groups([row[1] for row in running.values()])
            for path, _ in leases.values():
                path.unlink(missing_ok=True)
