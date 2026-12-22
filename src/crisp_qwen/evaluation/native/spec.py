"""Native task definitions and evaluation options."""

from crisp_qwen.core.job import Job

dataset_module = "adapters.product"
SCRIPTS = ("crisp_evaluation",)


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


def configure(config, args, *, current):
    from crisp_qwen.evaluation.native.protocol import SEEDS
    from crisp_qwen.core.io import require

    spec = config["spec"]
    if current:
        config.setdefault("seeds", SEEDS)
        require(
            config["seeds"]
            and len(set(config["seeds"])) == len(config["seeds"])
            and all(0 <= s < 2**32 for s in config["seeds"]),
            "Invalid or duplicate seed",
        )
    if "eval" in args.stages or "report" in args.stages:
        require(
            spec["splits"]["train_divisor"] == 3 and config["samples"] <= 500,
            "Native CRISP evaluation uses the first third and up to 500 samples per defect. Use --stages prepare,train,render for export only.",
        )
        require(config.get("eval_epochs", 1) > 0, "Expected positive epochs")


def initialize(state, plan, retry):
    pass


def evaluate(ctx):
    if ctx.p.seeded:
        yield from jobs(ctx.root, ctx.p)
    else:
        yield native_jobs(ctx.root, ctx.p)


def report(self):
    yield [
        Job(
            "report",
            "crisp_evaluation.py",
            (self.root,),
            (self.root / "REPORT.md", self.root / "native.json")
            + ((self.root / "native-seeds.csv",) if self.p.seeded else ()),
            cpu=True,
        )
    ]
