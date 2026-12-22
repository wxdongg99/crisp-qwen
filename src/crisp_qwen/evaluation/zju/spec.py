"""ZJU evaluation tasks. Protocols are frozen before any model is loaded."""

from crisp_qwen.core.io import require, read, atomic_json
from crisp_qwen.data.adapters.fabric import cohort
from crisp_qwen.core.job import Job, flags

dataset_module = "adapters.fabric"
SCRIPTS = (
    "check_zju_cohort",
    "zju_classification",
    "train_zju_classifier",
    "zju_full_detector",
    "verify_zju_classifier",
    "verify_zju_full",
    "summarize_zju_mixed",
)


def configure(config, args, *, current):
    pass


def initialize(state, plan, retry):
    for key in ("classifier", "detector"):
        template = state / (key + ".json")
        if template.exists() and not retry:
            require(read(template) == getattr(plan, key), f"Changed {key} protocol")
        else:
            atomic_json(template, getattr(plan, key))


def evaluate(self):
    cls, loc = self.scores / "cls", self.scores / "loc"
    pilot = self.root / "pilot"
    prep = flags(
        set=self.dest,
        pilot=pilot,
        out=cls,
        include_base=True,
        protocol=self.state / "classifier.json",
    )
    yield [
        Job(
            "classifier-inputs",
            "zju_classification.py",
            prep,
            (cls / "inputs", cls / "protocol.json"),
            "crisp",
            cpu=True,
        )
    ]
    yield [cohort(self, True)]
    tasks = []
    match = flags(
        root=loc,
        pilot=pilot,
        set=self.dest,
        match_classifier=cls,
        protocol=self.state / "detector.json",
    )
    for seed in self.p.classifier["seeds"]:
        detector = (loc / "localization" / self.p.method / str(seed),)
        tasks.append(
            Job(f"loc-{seed}", "zju_full_detector.py", match + flags(seed=seed), detector, "crisp")
        )
        models = tuple(cls / "runs" / m / str(seed) for m in [self.p.method, "base"])
        tasks.append(
            Job(f"cls-{seed}", "train_zju_classifier.py", flags(root=cls, seed=seed), models, "crisp")
        )
    yield tasks
    check_cls = flags(root=cls, pilot=pilot, also_cpu=True)
    check_loc = ("localization",) + flags(root=loc, pilot=pilot, replay=True)
    yield [
        Job("verify-cls", "verify_zju_classifier.py", check_cls, (cls / "verified.json",), "crisp"),
        Job("verify-loc", "verify_zju_full.py", check_loc, (loc / "verified.json",), "crisp"),
    ]


def report(self):
    args = flags(root=self.root, methods=self.p.method)
    tables = tuple(self.root / n for n in ("REPORT.md", "paired_summary.json", "paired_seeds.csv"))
    yield [Job("report", "summarize_zju_mixed.py", args, tables, cpu=True)]
