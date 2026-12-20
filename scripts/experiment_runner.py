"""Local process runner with stage barriers, isolated interpreters and signed outputs."""

import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from zju_common import ROOT, atomic_json, digest, read, require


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
    def __init__(self, root, gpus, stages, dry, resume=False):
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

    def complete(self, job, command):
        info = dict(command=command, script_sha=digest(Path(command[2])), files=files(job.outputs))
        plan = self.root / "experiment.json"
        if plan.is_file():
            info["plan_sha"] = digest(plan)
        atomic_json(self.record(job), info)

    def group(self, stage, jobs):
        """Wait for all children of a group before starting dependent work."""
        pending = [j for j in jobs if self.pending(stage, j)]
        running = {}
        try:
            while pending or running:
                for gpu in self.gpus:
                    if not pending or gpu in running:
                        continue
                    job = pending.pop(0)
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
                for gpu, (job, proc, log, cmd) in list(running.items()):
                    code = proc.poll()
                    if code is None:
                        continue
                    del running[gpu]
                    if code:
                        raise RuntimeError(
                            f"{job.key} exited {code}. See {log}\n{log.read_text(errors='replace')[-1200:]}"
                        )
                    self.complete(job, cmd)
        finally:
            for _, proc, _, _ in running.values():
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
            for _, proc, _, _ in running.values():
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
