"""Native task definitions and evaluation options."""

from crisp_qwen.core.job import Job


def methods(p):
    return [p.method, "crisp"] if getattr(p, "conditions_from", None) else [p.method]


def tasks(p):
    return ("cls", "loc") if len(p.labels) > 1 else ("loc",)


def jobs(root, p):
    base = root / "eval" / p.method
    yield [
        Job("eval-inputs", "crisp_evaluation.py", (root, "pack"), (base / "inputs",), "crisp", cpu=True)
    ]
    todo = []
    for seed in p.seeds:
        for task in tasks(p):
            out = base / task / str(seed)
            todo.append(
                Job(
                    f"fit-{task}-{seed}",
                    "crisp_evaluation.py",
                    (root, "fit", task, seed),
                    (out,),
                    "crisp",
                    resume=out,
                )
            )
    yield todo


def native_jobs(root, plan):
    out = root / "eval" / plan.method
    common = (
        "--sample_name",
        plan.category,
        "--mvtec_path",
        root / "units/mvtec-input",
        "--generated_data_path",
        root / "sets" / plan.method,
    )
    if getattr(plan, "eval_epochs", None):
        common += ("--epochs", plan.eval_epochs)
    jobs = []
    if len(plan.labels) > 1:
        jobs.append(
            Job(
                "native-cls",
                "train-classification.py",
                (*common, "--checkpoint_path", out / "cls"),
                (root / "workflow/native-cls.log",),
                "native",
            )
        )
    jobs.append(
        Job(
            "native-loc",
            "train-localization.py",
            (*common, "--save_path", out / "loc", "--log_path", out / "logs"),
            (root / "workflow/native-loc.log", out / "loc"),
            "native",
        )
    )
    return jobs
