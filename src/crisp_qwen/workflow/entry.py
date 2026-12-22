"""Stage-aware entry point for independent Qwen LoRAs and downstream evaluation."""

import argparse
import math
import sys
import subprocess
from pathlib import Path

from crisp_qwen.core.job import flags as flags
from crisp_qwen.workflow.registry import resolve
from crisp_qwen.data.masks.policy import minimum, MODES
from crisp_qwen.workflow.snapshot import INTERNAL, bootstrap, pin, pinned, invocation
from crisp_qwen.workflow.settings import identity
from crisp_qwen.core.io import ROOT
from crisp_qwen.workflow.gpu import Busy
from crisp_qwen.workflow.executors.lifetime import guarded
from crisp_qwen.workflow.plan import options
from crisp_qwen.workflow.stages import Experiment as Experiment
from crisp_qwen.core.io import atomic_json, locked, read, require

STAGES = ("data", "cache", "train", "render", "eval", "report")


def select_stages(value):
    requested = []
    for name in value.split(","):
        requested.extend(("data", "cache") if name == "prepare" else (name,))
    require(requested and set(requested) <= set(STAGES), "Unknown stage")
    return tuple(s for s in STAGES if s in requested)


def retryable(root):
    """Only logs and plan metadata may be left by the failed first stage."""
    for entry in root.iterdir():
        if entry.name in INTERNAL or entry.name in (".experiment.lock", "experiment.json"):
            continue
        if entry.name != "workflow" or entry.is_symlink() or not entry.is_dir():
            return False
        if any(
            not p.is_file() or (p.suffix != ".log" and p.name not in ("classifier.json", "detector.json"))
            for p in entry.iterdir()
        ):
            return False
    return True


def run(args, expected=None):
    path = args.run / "experiment.json"
    previous = read(path) if path.is_file() else None
    require(not args.resume or previous is not None, "No experiment to resume")
    retry = bool(previous and args.resume and "data" in args.stages and retryable(args.run))
    completed = bool(
        previous
        and args.categories
        and args.resume
        and not args.dry_run
        and (args.run / "workflow/report.json").is_file()
    )
    if previous and previous.get("version") == 3 and args.categories and not args.dry_run:
        tree = pinned(args.run, previous)
        if not (args.run / "code").exists():
            pin(args.run, tree)
        if completed:
            args.refresh_code = False
        elif not args.refresh_code:
            require(
                tree.name == ROOT.name,
                "A category has its own snapshot. Resume it directly or use --refresh-code on the batch.",
            )
    plan = options(args, previous, retry=retry, checking=completed)
    if expected is not None:
        require(plan.labels == expected, "Worker labels differ from the dispatch")
    runner = resolve(plan.spec).executor(
        args.run,
        args.gpus,
        () if completed else args.stages,
        args.dry_run,
        args.resume,
        wait=args.wait_for_gpu,
        retry_oom=args.retry_oom,
    )
    workflow = Experiment(runner, plan)
    if not args.dry_run:
        if previous is None:
            require(
                "data" in args.stages
                and not any(p.name not in INTERNAL | {".experiment.lock"} for p in args.run.iterdir()),
                "Start with data or prepare in a fresh run directory",
            )
        if previous is None or retry or args.refresh_code:
            if args.refresh_code:
                require(not (runner.state / "report.json").exists(), "Completed runs cannot be refreshed")
                for stage in STAGES:
                    for group in workflow.stages[stage]:
                        for job in group:
                            if runner.record(job).exists():
                                runner.pending(stage, job)
            if (args.categories or args.refresh_code) and (args.run / "code").resolve().name != ROOT.name:
                pin(args.run, ROOT)
            atomic_json(path, plan.to_dict())
        runner.state.mkdir(exist_ok=True)
        workflow.evaluator.initialize(runner.state, plan, retry)
    for stage in STAGES if completed else STAGES[: STAGES.index(args.stages[-1]) + 1]:
        workflow.process(stage)


def execute(args, expected=None):
    if args.dry_run:
        run(args, expected)
    else:
        with locked(args.run / ".experiment.lock"):
            run(args, expected)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--export-workers", type=int, help="Write a portable dispatch.json for N machines and exit"
    )
    p.add_argument("--plan", type=Path, help="Use dispatch.json with --worker INDEX/COUNT")
    p.add_argument("--stages", default="prepare,train,render,eval,report", help="prepare = data,cache")
    p.add_argument(
        "--refresh-code", action="store_true", help="Explicitly replace the code used by unfinished jobs"
    )
    p.add_argument("--gpus", default="0")
    p.add_argument("--wait-for-gpu", type=float, default=0, metavar="MINUTES")
    p.add_argument(
        "--retry-oom", action="store_true", help="Recheck memory and retry a resumable GPU job once"
    )
    p.add_argument("--keep-going", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument(
        "--dry-run", action="store_true", help="Show commands without creating files or loading weights"
    )
    p.add_argument(
        "--resume", action="store_true", help="Retry interrupted tasks after checking completed outputs"
    )
    p.add_argument("--dataset", help="zju (default), mvtec, visa or a JSON profile")
    p.add_argument("--category", help="One product directory, e.g. grid")
    p.add_argument(
        "--collect", nargs="+", type=Path, help="Merge portable worker result files from all partitions"
    )
    p.add_argument("--categories", nargs="+", help="Products or all. Each gets its own run directory.")
    p.add_argument("--worker", default="0/1", help="Disjoint product assignment INDEX/COUNT")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--skip-unsupported", action="store_true", default=None)
    p.add_argument(
        "--min-mask-area",
        "--min-mask-pixels",
        type=minimum,
        help="Minimum foreground pixels at 256px, or auto (default 1)",
    )
    p.add_argument("--label-policy", nargs="+", metavar="LABEL=POLICY")
    p.add_argument("--conditions-from", help="Root of the original CRISP sample_meta archive")
    p.add_argument("--root", help="Original data directory for the dataset")
    p.add_argument("--masks", help="Generated masks grouped by category and defect")
    for name in ("method", "config", "checkpoint"):
        p.add_argument("--" + name)
    p.add_argument("--labels", nargs="+", help="Selected defect directory names. Default to all.")
    for name in ("steps", "samples", "batch", "render-steps", "eval-epochs"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--scale", type=float)
    p.add_argument("--probability", type=float)
    p.add_argument("--augmentation", choices=["crisp-v2", "crisp", "legacy"])
    p.add_argument("--projection", choices=["area", "lfp"])
    p.add_argument("--mask-policy", choices=MODES)
    p.add_argument(
        "--allow-mixed-generation",
        action="store_true",
        help="Allow different generation code only with identical evaluation and data contracts",
    )
    return p


def restore_batch(a):
    """Restore only the explicit identity options of this worker. Hardware and stage requests stay local."""
    if a.resume and not a.plan and not a.collect and (a.run / "batch.json").is_file():
        require(not a.category, "Resume one category with --run BATCH/CATEGORY")
        batch = read(a.run / "batch.json")
        a.categories = a.categories or batch["categories"]
        persisted = a.run / ("settings-" + a.worker.split("/")[0] + ".json")
        if persisted.is_file():
            options = read(persisted)
            require(
                options == identity(argparse.Namespace(**options)),
                "Unexpected persisted runtime settings",
            )
            for key, value in options.items():
                if getattr(a, key) is None:
                    setattr(a, key, value)
        if not a.dataset:
            saved = next(
                (
                    read(a.run / n / "experiment.json")
                    for n in batch["categories"]
                    if (a.run / n / "experiment.json").is_file()
                ),
                {},
            )
            a.dataset = saved.get("dataset")
            a.projection = a.projection or saved.get("projection")


def parse_args():
    a = parser().parse_args()
    identity(a)
    a.run = a.run.resolve()
    if a.dataset and a.dataset.endswith(".json"):
        a.dataset = str(Path(a.dataset).resolve())
    a.stages = select_stages(a.stages)
    require(math.isfinite(a.wait_for_gpu) and a.wait_for_gpu >= 0, "Invalid GPU wait time")
    a.gpus = a.gpus.split(",")
    require(
        all(g.isdecimal() for g in a.gpus) and len(set(map(int, a.gpus))) == len(a.gpus),
        "Invalid GPU IDs",
    )
    a.gpus = [str(int(g)) for g in a.gpus]
    restore_batch(a)
    require(not a.refresh_code or a.resume, "--refresh-code requires --resume")
    require(not a.keep_going or a.categories or a.plan, "--keep-going requires a batch")
    require(
        not a.allow_mixed_generation or a.categories or a.collect,
        "Use --allow-mixed-generation with a batch or collection",
    )
    return a


def main():
    a = parse_args()
    bootstrap(a)
    expected = {}
    if a.plan:
        from crisp_qwen.workflow.batch import apply_dispatch

        expected = apply_dispatch(a)
    if a.export_workers is not None:
        require(a.categories and not a.collect and not a.dry_run, "Export requires --categories")
    if a.collect:
        from crisp_qwen.workflow.batch import collect

        require(
            not a.dry_run and not a.category and not a.categories,
            "--collect only needs --run and worker files",
        )
        with locked(a.run / ".batch.lock"):
            collect(a.run, a.collect, allow_partial=a.allow_partial, allow_mixed=a.allow_mixed_generation)
        return
    if a.categories:
        run_batch(a, expected)
    else:
        require(a.worker == "0/1", "--worker needs --categories")
        execute(a)


def resume_category(item, expected):
    """A separately refreshed category keeps its own code even when its batch is resumed."""
    path = item.run / "experiment.json"
    if (
        item.resume
        and path.is_file()
        and not (item.refresh_code or item.dry_run or (item.run / "workflow/report.json").is_file())
    ):
        plan = read(path)
        if plan.get("snapshot_id") and plan["snapshot_id"] != ROOT.name:
            require(not item.plan and not plan.get("dispatch_sha"), "Cannot substitute dispatched code")
            argv = flags(
                run=item.run,
                resume=True,
                stages=",".join(item.stages),
                gpus=",".join(item.gpus),
                retry_oom=item.retry_oom,
                wait_for_gpu=item.wait_for_gpu,
                **identity(item),
            )
            cmd, env = invocation(pinned(item.run, plan), list(map(str, argv)), plan["snapshot_id"])
            code = subprocess.call(guarded(cmd), env=env, start_new_session=True)
            if code == 75:
                raise Busy("GPU busy in individually refreshed category")
            require(not code, f"Category {item.category} failed in its own snapshot (exit {code})")
            return
    execute(item, expected)


def run_batch(a, expected):
    from crisp_qwen.workflow.batch import categories, partition, package, collect

    names = categories(a)
    if a.export_workers is not None:
        from crisp_qwen.workflow.batch import export_dispatch

        plans = []
        for name in names:
            item = argparse.Namespace(**vars(a))
            item.category = name
            plans.append(options(item, None))
        export_dispatch(a, names, plans)
        return
    failures = {}
    failure_file = a.run / (
        "batch-failures-" + a.worker.split("/")[0] + ".json"
        if a.worker != "0/1"
        else "batch-failures.json"
    )
    assigned = partition(a.run, names, a.worker, a.dry_run)
    if not a.dry_run and not a.plan:
        settings = a.run / ("settings-" + a.worker.split("/")[0] + ".json")
        if not settings.exists():
            atomic_json(settings, identity(a))
    for name in assigned:
        item = argparse.Namespace(**vars(a))
        item.run = a.run / name
        item.category = name
        if "data" in item.stages and not (item.run / "experiment.json").exists():
            item.resume = False
            item.refresh_code = False
        try:
            resume_category(item, expected.get(name))
        except (ValueError, RuntimeError, OSError) as exc:
            if not a.keep_going or a.dry_run or isinstance(exc, Busy):
                raise
            failures[name] = str(exc)
            atomic_json(failure_file, failures)
    if not (a.dry_run or a.plan or failures):
        atomic_json(settings, identity(a))
    if a.refresh_code and not failures:
        pin(a.run, ROOT)
    if not failures and failure_file.exists() and not a.dry_run:
        atomic_json(failure_file, {})
    if "report" in a.stages and not a.dry_run:
        index, count = map(int, a.worker.split("/"))
        path = package(a.run, index, failures=failures, allow_mixed=a.allow_mixed_generation)
        print(f"Worker bundle {path}")
        if count == 1 and (not failures or a.allow_partial):
            collect(a.run, [path], allow_partial=a.allow_partial, allow_mixed=a.allow_mixed_generation)
    if failures:
        raise RuntimeError(f"Failed categories: {list(failures)}. See batch-failures*.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        raise SystemExit(75 if isinstance(exc, Busy) else 1)
