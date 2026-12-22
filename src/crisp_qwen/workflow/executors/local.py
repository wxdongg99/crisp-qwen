"""Local process runner with stage barriers, isolated interpreters and signed outputs."""

import os
import shlex
import signal
import subprocess
import time
import threading
from contextlib import contextmanager
from pathlib import Path

from crisp_qwen.workflow.gpu import Admission, Busy, kind
from crisp_qwen.workflow.integrity import MANIFEST, differing, validate
from crisp_qwen.workflow.migrations import verify_receipt
from crisp_qwen.core.io import ROOT, atomic_json, read, require
from crisp_qwen.core.hashing import digest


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
    def __init__(self, root, gpus, stages, dry, resume=False, *, wait=0, retry_oom=False):
        self.retry_oom = retry_oom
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
                verify_receipt(self.root / "experiment.json", saved)
            now = files(job.outputs)
            changed = differing(saved["files"], now)
            moved = " Was the run directory moved?" if saved["files"].keys().isdisjoint(now) else ""
            require(not changed, f"Changed outputs of {job.key}: {changed[:3]}.{moved}")
            print("verified", job.key, flush=True)
            return False
        if stage not in self.stages:
            require(self.dry, f"Missing prerequisite {job.key}. Run stage {stage} first.")
            return False
        if not self.dry and (self.state / (job.key + ".log")).exists():
            require(self.resume, f"Interrupted job {job.key}. Add --resume to continue.")
        return True

    def complete(self, job, command, allocation=None, stage=None):
        info = dict(command=command, script_sha=digest(Path(command[2])), files=files(job.outputs))
        if allocation:
            self.admission.complete(allocation, job.outputs)
            info["gpu"] = allocation
        plan = self.root / "experiment.json"
        if plan.is_file():
            info["plan_sha"] = digest(plan)
            if MANIFEST.is_file():
                info.update(snapshot_id=ROOT.name, stage=stage)
                if stage == "report":
                    from crisp_qwen.workflow.migrations import annotate

                    annotate(self.root)
                    info["files"] = files(job.outputs)
        atomic_json(self.record(job), info)

    def group(self, stage, jobs):
        """Wait for all children of a group before starting dependent work."""
        with shutdown_signals() as check:
            self._group(stage, jobs, check)

    def _group(self, stage, jobs, check):
        pending = [j for j in jobs if self.pending(stage, j)]
        running = {}
        leases = {}
        ask = {}
        waiting = None
        retried = set()
        try:
            while pending or running:
                for gpu in self.gpus:
                    check()
                    if not pending or gpu in running:
                        continue
                    job = pending[0]
                    if not (job.cpu or self.dry or stage == "data"):
                        task = kind(stage, job.key)
                        if time.monotonic() < ask.get((gpu, task), 0):
                            continue
                        lease = self.admission.reserve(gpu, task)
                        if not lease:
                            ask[gpu, task] = time.monotonic() + min(5, self.wait or 5)
                            continue
                        leases[gpu] = lease
                    waiting = None
                    pending.pop(0)
                    cmd, cwd, env = job.command(gpu)
                    if job.resume and job.resume.exists():
                        require(
                            self.resume or self.dry or job.key in retried,
                            f"Found partial {job.key}. Add --resume.",
                        )
                        cmd.append("--resume")
                    print(
                        f"[{stage}] {job.key} CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(cmd)}",
                        flush=True,
                    )
                    if self.dry:
                        continue
                    if MANIFEST.is_file():
                        validate(ROOT, os.environ["CRISP_SNAPSHOT"])
                    log = self.state / (job.key + ".log")
                    if log.exists():
                        log.rename(log.with_suffix(f".{time.time_ns()}.log"))
                    if gpu in leases:
                        env["CRISP_PEAK_FILE"] = str(log.with_suffix(".peak"))
                        log.with_suffix(".peak").unlink(missing_ok=True)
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
                        raise Busy(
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
                        if (
                            reason
                            and self.retry_oom
                            and job.resume
                            and job.key not in retried
                            and gpu in leases
                        ):
                            stop_groups([proc])
                            del running[gpu]
                            self.admission.release(leases.pop(gpu)[0])
                            pending.append(job)
                            retried.add(job.key)
                            print(f"{job.key}: OOM, rechecking GPU before one retry", flush=True)
                            continue
                        raise RuntimeError(f"{reason}{job.key} exited {code}. See {log}\n{error[-1200:]}")
                    del running[gpu]
                    lease = leases.pop(gpu, None)
                    if lease:
                        self.admission.release(lease[0])
                        peak = log.with_suffix(".peak")
                        if peak.is_file():
                            lease[1].update(
                                peak_mib=float(peak.read_text()), retries=int(job.key in retried)
                            )
                            peak.unlink()
                    self.complete(job, cmd, lease[1] if lease else None, stage)
        finally:
            stop_groups([row[1] for row in running.values()])
            for path, _ in leases.values():
                self.admission.release(path)
