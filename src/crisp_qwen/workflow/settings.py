"""Where every CLI option belongs. The entry point refuses options that are not listed here."""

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
