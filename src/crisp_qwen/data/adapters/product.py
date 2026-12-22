"""Product layout, independent data units and mask-bank validation."""

from pathlib import Path
from crisp_qwen.core.io import require
from crisp_qwen.data.masks.policy import minimum, MODES
from crisp_qwen.core.job import Job
from crisp_qwen.data.spec import component
from crisp_qwen.data.adapters.anomalydiffusion import folders, labels_for, images, mask_provider

UNIT_FORMAT = "product"
SCRIPTS = ("anomaly_data",)


def configure(config, args, *, initial, current):
    spec = config["spec"]
    mask_provider(spec, config.get("conditions_from"))
    config.setdefault("category", spec.get("category"))
    require(
        config.get("category") and config["category"] != "all",
        "Set --category to one product per run",
    )
    component(config["category"])
    labels = config.get("labels")
    if not args.dry_run or not labels:
        config["labels"] = labels_for(spec, Path(config["root"]), config["category"], labels)
    else:
        require(len(set(map(component, labels))) == len(labels), "Duplicate defect names")
    if current:
        config.setdefault("min_mask_area", spec.get("min_mask_area", 1))
        config["min_mask_area"] = minimum(config["min_mask_area"])
        policy = config.get("label_policy", {})
        if isinstance(policy, list):
            items = [kv.split("=", 1) for kv in policy]
            require(
                all(len(t) == 2 for t in items) and len(dict(items)) == len(items),
                "Expected unique LABEL=POLICY",
            )
            policy = dict(items)
        require(
            all(k in config["labels"] and mode in MODES for k, mode in policy.items()),
            "Unsupported label policy",
        )
        config["label_policy"] = policy
        if config.get("conditions_from"):
            require(config["method"] != "crisp", "Reserve the name crisp for the reference")
            require(
                not policy and config["mask_policy"] == "strict" and spec["resize"] == "stretch",
                "Archive replay requires strict, unpadded slots",
            )
        if config.get("skip_unsupported") and initial:
            path = Path(config["root"]) / config["category"] / folders(spec)["defects"]
            sizes = {k: len(images(path / k)) for k in config["labels"]}
            config["skipped"] = {k: n for k, n in sizes.items() if n < spec["splits"]["train_divisor"]}
            config["labels"] = [k for k in config["labels"] if k not in config["skipped"]]
            require(config["labels"], "No trainable defect in category")


def units(root, plan):
    return {key: root / "units" / key for key in plan.labels}


def jobs(self):
    targets = [self.units / "cohort.json", self.units / "mvtec-input"]
    if getattr(self.p, "conditions_from", None):
        targets.append(self.units / "reference")
    for job in self.jobs.values():
        targets.extend([job / "pilot/data", job / "data"])
    yield [Job("source", "anomaly_data.py", ("prepare", self.root), tuple(targets), cpu=True)]


def discover(base, spec):
    at = folders(spec)
    return sorted(
        p.name
        for p in Path(base).iterdir()
        if (p / at["defects"]).is_dir() and (p / at["truth"]).is_dir()
    )
