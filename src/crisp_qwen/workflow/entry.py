"""Stage-aware entry point for independent Qwen LoRAs and downstream evaluation."""

import argparse
import sys
import subprocess
from pathlib import Path

from crisp_qwen.core.job import flags as flags
from crisp_qwen.workflow.registry import resolve
from crisp_qwen.workflow.snapshot import INTERNAL, bootstrap, pin, pinned, invocation
from crisp_qwen.workflow.settings import identity, parser, parse_devices
from crisp_qwen.core.io import ROOT
from crisp_qwen.workflow.gpu import Busy
from crisp_qwen.workflow.executors.lifetime import guarded
from crisp_qwen.workflow.plan import Plan, options
from crisp_qwen.workflow.collection import RECEIPT, verify_batch
from crisp_qwen.workflow.receipts import report_claim, verify_history, verify_job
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


def check_terminal(root, previous):
    """Validate the published report before dispatch, refresh or verification of prior tasks."""
    require(previous is not None, f"Missing experiment.json for {root}/workflow/report.json")
    workflow = Experiment(root, Plan(previous))
    for group in workflow.stages["report"]:
        for job in group:
            verify_job(root, "report", job)
    return workflow


def verify_completed(args, previous, expected):
    workflow = check_terminal(args.run, previous)
    tree = pinned(args.run, previous) if previous.get("version") == 3 else None
    plan = options(args, previous, verified_tree=tree)
    require(expected is None or plan.labels == expected, "Worker labels differ from the dispatch")
    verify_history(workflow, complete=True)
    if args.refresh_code:
        print(f"{args.run}: completed run is immutable, --refresh-code skipped", flush=True)
    print(f"verified completed run {args.run}", flush=True)


def check_legacy_reports(root, worker):
    """Older snapshots do not check terminal claims on stage-limited resumes."""
    roots = [root]
    if (root / "batch.json").is_file():
        from crisp_qwen.workflow.batch import partition

        names = read(root / "batch.json")["categories"]
        roots = [root / name for name in partition(root, names, worker, True)]
    for member in roots:
        if report_claim(member):
            plan = read(member / "experiment.json")
            if plan.get("version") == 3:
                verify_history(check_terminal(member, plan), complete=True)


def persist(args, plan, workflow, previous, retry):
    if previous is None:
        require(
            "data" in args.stages
            and not any(p.name not in INTERNAL | {".experiment.lock"} for p in args.run.iterdir()),
            "Start with data or prepare in a fresh run directory",
        )
    if previous is None or retry or args.refresh_code:
        if args.refresh_code:
            verify_history(workflow, complete=False)
        if (args.categories or args.refresh_code) and (args.run / "code").resolve().name != ROOT.name:
            pin(args.run, ROOT)
        atomic_json(args.run / "experiment.json", plan.to_dict())
    workflow.state.mkdir(exist_ok=True)
    workflow.evaluator.initialize(workflow.state, plan, retry)


def run(args, expected=None):
    path = args.run / "experiment.json"
    previous = read(path) if path.is_file() else None
    require(not args.resume or previous is not None, "No experiment to resume")
    if not args.dry_run and report_claim(args.run):
        verify_completed(args, previous, expected)
        return False
    if previous and previous.get("version") == 3 and args.categories and not args.dry_run:
        tree = pinned(args.run, previous)
        if not (args.run / "code").exists():
            pin(args.run, tree)
        require(args.refresh_code or tree.name == ROOT.name, "Category has its own snapshot")
    retry = bool(previous and args.resume and "data" in args.stages and retryable(args.run))
    plan = options(args, previous, retry=retry)
    require(expected is None or plan.labels == expected, "Worker labels differ from the dispatch")
    workflow = Experiment(args.run, plan)
    runner = resolve(plan.spec).executor(
        args.run,
        args.gpus,
        args.stages,
        args.dry_run,
        args.resume,
        wait=args.wait_for_gpu,
        retry_oom=args.retry_oom,
    )
    if not args.dry_run:
        persist(args, plan, workflow, previous, retry)
    for stage in STAGES[: STAGES.index(args.stages[-1]) + 1]:
        workflow.process(stage, runner)
    return True


def execute(args, expected=None):
    if args.dry_run:
        return run(args, expected)
    with locked(args.run / ".experiment.lock"):
        return run(args, expected)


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
    parse_devices(a)
    if a.verify_batch:
        require(
            not any(
                (
                    a.collect,
                    a.categories,
                    a.category,
                    a.refresh_code,
                    a.resume,
                    a.plan,
                    a.dry_run,
                    a.export_workers,
                )
            ),
            "--verify-batch only verifies an existing collection",
        )
    if a.resume and (a.run / RECEIPT).exists():
        verify_batch(a.run)
    restore_batch(a)
    require(not a.refresh_code or a.resume, "--refresh-code requires --resume")
    require(not a.keep_going or a.categories or a.plan, "--keep-going requires a batch")
    require(
        not a.allow_mixed_generation or a.categories or a.collect,
        "Use --allow-mixed-generation with a batch or collection",
    )
    return a


def verify_local_batch(a):
    """Never hand a sealed batch back to a historical publisher which could overwrite its bundles."""
    require((a.run / "batch.json").is_file(), "Use --verify-batch to check a portable collection")
    batch = read(a.run / "batch.json")
    names = batch["categories"]
    selected = names if a.categories == ["all"] else [n for word in a.categories for n in word.split(",")]
    require(
        selected == names and a.worker == "0/1" and batch["assignments"] == [names],
        "Use the original batch membership or --verify-batch",
    )
    for name in names:
        item = argparse.Namespace(**vars(a))
        item.run = a.run / name
        item.category = name
        with locked(item.run / ".experiment.lock"):
            verify_completed(item, read(item.run / "experiment.json"), None)
    print("verified complete batch", a.run, flush=True)


def main():
    a = parse_args()
    if a.verify_batch:
        payload = verify_batch(a.run, "partial-" if a.allow_partial else "")
        print("verified", "complete" if payload["complete"] else "partial", "batch", len(payload["runs"]))
        return
    if a.resume and not (a.dry_run or a.plan or a.collect) and (a.run / RECEIPT).is_file():
        return verify_local_batch(a)
    if bootstrap(a):
        with locked(a.run / ".experiment.lock"):
            verify_completed(a, read(a.run / "experiment.json"), None)
        return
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
        and not (item.refresh_code or item.dry_run or report_claim(item.run))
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
            return True
    return execute(item, expected)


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
    sealed = not a.dry_run and (a.run / RECEIPT).is_file()
    if sealed:
        require(a.resume, "Use --resume or --verify-batch for a completed batch")
    assigned = partition(a.run, names, a.worker, a.dry_run)
    if not (sealed or a.dry_run or a.plan):
        settings = a.run / ("settings-" + a.worker.split("/")[0] + ".json")
        if not settings.exists():
            atomic_json(settings, identity(a))
    changed = False
    for name in assigned:
        item = argparse.Namespace(**vars(a))
        item.run = a.run / name
        item.category = name
        if "data" in item.stages and not (item.run / "experiment.json").exists():
            item.resume = False
            item.refresh_code = False
        try:
            changed = resume_category(item, expected.get(name)) or changed
        except (ValueError, RuntimeError, OSError) as exc:
            if sealed or not a.keep_going or a.dry_run or isinstance(exc, Busy):
                raise
            failures[name] = str(exc)
            atomic_json(failure_file, failures)
    if sealed:
        print("verified complete batch", a.run, flush=True)
        return
    if changed and not (a.dry_run or a.plan or failures):
        atomic_json(settings, identity(a))
    if changed and a.refresh_code and not failures:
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
