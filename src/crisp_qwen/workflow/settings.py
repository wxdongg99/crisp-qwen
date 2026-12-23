"""Where every CLI option belongs. The entry point refuses options that are not listed here."""

import argparse
import math
from pathlib import Path
from crisp_qwen.data.masks.policy import minimum, MODES
from crisp_qwen.core.io import require

# Part of the experiment and identical on every machine.
PORTABLE = (
    "method",
    "steps",
    "samples",
    "render_steps",
    "batch",
    "scale",
    "augmentation",
    "projection",
    "probability",
    "mask_policy",
    "min_mask_area",
    "skip_unsupported",
    "label_policy",
    "seeds",
    "eval_epochs",
    "labels",
)
# Part of the experiment, but chosen per machine or per category.
LOCAL = (
    "dataset",
    "category",
    "root",
    "masks",
    "config",
    "checkpoint",
    "conditions_from",
    "dispatch_sha",
)
# Execution only. Never stored in a plan.
RUNTIME = (
    "run",
    "resume",
    "stages",
    "dry_run",
    "gpus",
    "categories",
    "worker",
    "wait_for_gpu",
    "keep_going",
    "retry_oom",
    "allow_partial",
    "verify_batch",
    "allow_mixed_generation",
    "refresh_code",
    "collect",
    "export_workers",
    "plan",
)


def identity(args):
    unknown = vars(args).keys() - {*PORTABLE, *LOCAL, *RUNTIME}
    require(not unknown, f"Classify new options in workflow/settings.py: {sorted(unknown)}")
    return {k: v for k, v in vars(args).items() if k not in RUNTIME and v is not None}


def parser():
    p = argparse.ArgumentParser(
        description="Run a frozen generation and evaluation workflow", allow_abbrev=False
    )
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
        "--verify-batch",
        action="store_true",
        help="Check published batch outputs without scheduling tasks",
    )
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


def parse_devices(a):
    require(math.isfinite(a.wait_for_gpu) and a.wait_for_gpu >= 0, "Invalid GPU wait time")
    a.gpus = a.gpus.split(",")
    require(
        all(g.isdecimal() for g in a.gpus) and len(set(map(int, a.gpus))) == len(a.gpus),
        "Invalid GPU IDs",
    )
    a.gpus = [str(int(g)) for g in a.gpus]
