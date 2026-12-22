"""Stage-aware entry point for independent Qwen LoRAs and downstream evaluation."""

import argparse
import math
import os
import sys
from pathlib import Path

from crisp_qwen.data.adapters.anomalydiffusion import labels_for, images
from crisp_qwen.data.spec import component, profile
from crisp_qwen.core.job import Job
from crisp_qwen.workflow.executors.local import Runner, revisions
from crisp_qwen.evaluation.native.protocol import SEEDS
from crisp_qwen.core.io import atomic_json, locked, read, require
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.data.zju.protocol import DEFAULT_BANK, bank_plan
from crisp_qwen.core.naming import valid_name

STAGES = ("data", "cache", "train", "render", "eval", "report")


def flags(**options):
    """Construct argv directly. A list is one multi-value flag, never a shell expression."""
    parts = []
    for name, value in options.items():
        if value is None or value is False:
            continue
        parts.append("--" + name.replace("_", "-"))
        if value is not True:
            parts.extend(value if isinstance(value, list) else [value])
    return tuple(parts)


def select_stages(value):
    requested = []
    for name in value.split(","):
        requested.extend(("data", "cache") if name == "prepare" else (name,))
    require(requested and set(requested) <= set(STAGES), "Unknown stage")
    return tuple(s for s in STAGES if s in requested)


def path_option(value, env, dry):
    raw = value or os.environ.get(env)
    require(raw or dry, f"Missing path. Set {env} or use a CLI override")
    return str(Path(raw).expanduser().resolve()) if raw else "$" + env


def options(args, saved, *, retry=False):
    """Resolve defaults once. A restarted run must preserve its dataset and generation plan."""
    base = bank_plan()
    defaults = dict(
        dataset="zju",
        method="qwen_lora",
        steps=base["generator_step"],
        samples=base["ids_per_pattern"],
        render_steps=base["render_steps"],
        batch=base["render_batch"],
        scale=base["scales"][0],
        augmentation="crisp-v2",
        projection="area",
        mask_policy="strict",
        shards=len(args.gpus),
    )
    config = dict(defaults if saved is None else saved)
    if retry:
        if (
            (args.dataset and args.dataset != config["dataset"])
            or (args.root and args.root != config.get("root"))
            or (args.category and args.category != config.get("category"))
        ):
            config.pop("labels", None)
            if args.dataset and args.dataset != config["dataset"]:
                config = dict(defaults)
        if args.conditions_from and not config.get("conditions_from") and not args.masks:
            config.pop("masks", None)
        if config.pop("skipped", None) and not args.labels:
            config.pop("labels", None)
    current = revisions()
    if saved is None or retry or "code" in config:
        config["code"] = current
    for k, v in vars(args).items():
        if (
            k
            not in (
                "run",
                "resume",
                "stages",
                "dry_run",
                "gpus",
                "categories",
                "worker",
                "wait_for_gpu",
                "keep_going",
                "allow_partial",
                "refresh_code",
                "collect",
                "export_workers",
                "plan",
            )
            and v is not None
        ):
            config[k] = v
    spec = profile(config["dataset"])
    zju = spec["layout"] == "zju"
    require(valid_name(config["method"]) and config["method"] != "bank", "Use a non-reserved method name")
    require(
        all(config[k] > 0 for k in ("steps", "samples", "render_steps", "batch"))
        and math.isfinite(config["scale"])
        and config["scale"] > 1,
        "Invalid budget or CFG scale",
    )
    if "probability" in config:
        require(
            config["augmentation"] != "legacy" and 0 <= config["probability"] <= 1,
            "Invalid augmentation probability",
        )
    if config.get("conditions_from"):
        config["conditions_from"] = str(Path(config["conditions_from"]).resolve())
    mask_env = spec["masks_env"]
    if config.get("conditions_from") and os.environ.get(mask_env + "_ARCHIVE"):
        mask_env += "_ARCHIVE"
    config.update(
        spec=spec,
        root=path_option(config.get("root"), spec["root_env"], args.dry_run),
        masks=path_option(config.get("masks"), mask_env, args.dry_run),
    )
    if zju:
        require(
            not any(
                k in config
                for k in ("conditions_from", "seeds", "min_mask_area", "skip_unsupported", "label_policy")
            ),
            "Product settings do not apply to frozen ZJU",
        )
        require(
            config.get("category", spec["category"]) == spec["category"]
            and config.get("labels", CLASSES) == CLASSES,
            "Use the complete frozen ZJU cohort",
        )
        require(
            config["samples"] == base["ids_per_pattern"] and config["mask_policy"] == "strict",
            "Use the frozen full ZJU bank",
        )
        require("eval_epochs" not in config, "ZJU epochs come from the evaluation protocols")
        config.update(category=spec["category"], labels=CLASSES)
        config.setdefault("classifier", read(CONFIGS / "zju_classification.json"))
        detector = read(DEFAULT_BANK)
        detector.update(
            generator_step=config["steps"],
            render_steps=config["render_steps"],
            render_batch=config["batch"],
        )
        config.setdefault("detector", detector)
        for key in ("raw", "native"):
            config[key] = path_option(config.get(key), "ZJU_" + key.upper(), args.dry_run)
    else:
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
        if saved is None or retry or "code" in config:
            config.setdefault("min_mask_area", spec.get("min_mask_area", 1))
            require(
                type(config["min_mask_area"]) is int and 1 <= config["min_mask_area"] < 256**2,
                "Invalid minimum mask area",
            )
            config.setdefault("seeds", SEEDS)
            require(
                config["seeds"]
                and len(set(config["seeds"])) == len(config["seeds"])
                and all(0 <= s < 2**32 for s in config["seeds"]),
                "Invalid or duplicate seed",
            )
            policy = config.get("label_policy", {})
            if isinstance(policy, list):
                items = [kv.split("=", 1) for kv in policy]
                require(
                    all(len(t) == 2 for t in items) and len(dict(items)) == len(items),
                    "Expected unique LABEL=POLICY",
                )
                policy = dict(items)
            require(
                all(
                    k in config["labels"] and mode in ("strict", "valid", "cycle")
                    for k, mode in policy.items()
                ),
                "Unsupported label policy",
            )
            config["label_policy"] = policy
            if config.get("conditions_from"):
                require(config["method"] != "crisp", "Reserve the name crisp for the reference")
                require(
                    not policy and config["mask_policy"] == "strict" and spec["resize"] == "stretch",
                    "Archive replay requires strict, unpadded slots",
                )
            if config.get("skip_unsupported") and (saved is None or retry):
                path = Path(config["root"]) / config["category"] / "test"
                sizes = {k: len(images(path / k)) for k in config["labels"]}
                config["skipped"] = {
                    k: n for k, n in sizes.items() if n < spec["splits"]["train_divisor"]
                }
                config["labels"] = [k for k in config["labels"] if k not in config["skipped"]]
                require(config["labels"], "No trainable defect in category")
        if "eval" in args.stages or "report" in args.stages:
            require(
                spec["splits"]["train_divisor"] == 3 and config["samples"] <= 500,
                "Native CRISP evaluation uses the first third and up to 500 samples per defect. Use --stages prepare,train,render for export only.",
            )
            require(config.get("eval_epochs", 1) > 0, "Expected positive epochs")
    if config["projection"] == "lfp":
        for k in ("config", "checkpoint"):
            config[k] = path_option(config.get(k), "LFP_" + k.upper(), args.dry_run)
    else:
        require(
            not config.get("config") and not config.get("checkpoint"), "LFP paths need --projection lfp"
        )
    require(
        saved is None or retry or saved == config,
        "Experiment settings or source revision changed. Use a new run directory.",
    )
    return argparse.Namespace(**config)


class Experiment:
    def __init__(self, runner, plan):
        self.runner, self.p = runner, plan
        self.root = runner.root
        self.zju = plan.spec["layout"] == "zju"
        self.units = self.root / "units"
        self.jobs = {"zju": self.root} if self.zju else {k: self.units / k for k in plan.labels}
        self.dest = self.root / "sets" / plan.method
        self.scores = self.root / "eval" / plan.method

    def process(self, stage):
        for jobs in getattr(self, stage)():
            self.runner.group(stage, jobs)

    def cohort(self, source=False):
        p = self.p
        name = p.method if source else "bank"
        check = self.root / "checks" / (name + ".json")
        opts = flags(native=p.native, small=p.root, data=self.root / "data", output=check)
        if source:
            opts += flags(set=self.dest, control=self.scores / "cls/inputs/base.npy")
        return Job("check-" + name, "check_zju_cohort.py", opts, (check,), cpu=True)

    def data(self):
        if not self.zju:
            targets = [self.units / "cohort.json", self.units / "mvtec-input"]
            if getattr(self.p, "conditions_from", None):
                targets.append(self.units / "reference")
            for job in self.jobs.values():
                targets.extend([job / "pilot/data", job / "data"])
            yield [Job("source", "anomaly_data.py", ("prepare", self.root), tuple(targets), cpu=True)]
            return
        pilot = self.root / "pilot"
        bank = self.root / "data"
        common = flags(small=self.p.root, raw=self.p.raw)
        pairs = common + flags(dest=pilot / "data")
        masks = common + flags(masks=self.p.masks, out=bank, base_mode=self.p.spec["background"])
        normal = common + flags(data=pilot / "data", dest=pilot / "probe")
        yield [
            Job("pairs", "zju_pairs.py", pairs, (pilot / "data",), cpu=True),
            Job("bank", "zju_maskbank.py", masks, (bank,), cpu=True),
        ]
        yield [Job("normal", "zju_probe_data.py", normal, (pilot / "probe",), cpu=True), self.cohort()]

    def cache(self):
        p = self.p
        runtime = "lfp" if p.projection == "lfp" else "qwen"
        common = flags(
            augmentation=p.augmentation,
            steps_per_pattern=p.steps,
            projection=p.projection,
            augment_probability=getattr(p, "probability", None),
            config=getattr(p, "config", None),
            checkpoint=getattr(p, "checkpoint", None),
        )
        views, features = [], []
        for label, job in self.jobs.items():
            inputs = job / "train/inputs"
            file = job / "train/features.safetensors"
            prep = flags(data=job / "pilot/data", out=inputs) + common
            encode = flags(inputs=inputs, output=file)
            views.append(Job("views-" + label, "zju_lfp.py", prep, (inputs,), runtime))
            features.append(Job("features-" + label, "cache_zju_lfp.py", encode, (file,)))
        yield views
        yield features

    def train(self):
        train, audits = [], []
        for label in self.p.labels:
            root = (self.root if self.zju else self.jobs[label]) / "train"
            target = label if self.zju else "adapter"
            args = flags(root=root, steps=self.p.steps, tune="lora", objective="global")
            args += flags(pattern=label) if self.zju else flags(name=target)
            train.append(
                Job("train-" + label, "train_zju_lfp.py", args, (root / target,), resume=root / target)
            )
        yield train
        for label, job in self.jobs.items():
            root = job / "train"
            runs = self.p.labels if self.zju else ["adapter"]
            check = flags(root=root, pilot=job / "pilot", through=self.p.steps, runs=runs)
            outputs = (root / "audit-runs.json", root / "validation-runs.csv")
            audits.append(Job("audit-" + label, "verify_lfp_training.py", check, outputs, cpu=True))
        yield audits

    def render(self):
        p = self.p
        common = flags(full=True, scales=p.scale, steps=p.render_steps, batch=p.batch)
        setting = f"cfg-{p.scale:g}"
        renders = []
        if self.zju:
            source = flags(
                data=self.root / "data", pattern_root=self.root / "train", pattern_step=p.steps
            )
            for i in range(p.shards):
                out = self.root / "render" / f"gpu{i}"
                args = source + flags(dest=out, shards=p.shards, shard=i) + common
                renders.append(Job(f"render-{i}", "zju_cfg.py", args, (out,), resume=out))
            args = flags(
                data=self.root / "data",
                render=[j.outputs[0] for j in renders],
                setting=setting,
                dest=self.dest,
            )
            export = Job("export", "zju_sets.py", args, (self.dest,), cpu=True)
        else:
            for label, job in self.jobs.items():
                out = job / "render"
                ckpt = job / f"train/adapter/step-{p.steps:05d}"
                args = flags(checkpoint=ckpt, data=job / "data", dest=out) + common
                renders.append(Job("render-" + label, "zju_cfg.py", args, (out,), resume=out))
            export = Job("export", "anomaly_data.py", ("export", self.root), (self.dest,), cpu=True)
        yield renders
        yield [export]

    def eval(self):
        if not self.zju:
            from crisp_qwen.evaluation.native.spec import native_jobs

            if hasattr(self.p, "seeds"):
                from crisp_qwen.evaluation.native.spec import jobs

                yield from jobs(self.root, self.p)
            else:
                yield native_jobs(self.root, self.p)
            return
        cls, loc = self.scores / "cls", self.scores / "loc"
        pilot = self.root / "pilot"
        prep = flags(
            set=self.dest,
            pilot=pilot,
            out=cls,
            include_base=True,
            protocol=self.runner.state / "classifier.json",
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
        yield [self.cohort(True)]
        tasks = []
        match = flags(
            root=loc,
            pilot=pilot,
            set=self.dest,
            match_classifier=cls,
            protocol=self.runner.state / "detector.json",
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
        if self.zju:
            args = flags(root=self.root, methods=self.p.method)
            tables = tuple(
                self.root / n for n in ("REPORT.md", "paired_summary.json", "paired_seeds.csv")
            )
            yield [Job("report", "summarize_zju_mixed.py", args, tables, cpu=True)]
        else:
            yield [
                Job(
                    "report",
                    "crisp_evaluation.py",
                    (self.root,),
                    (self.root / "REPORT.md", self.root / "native.json")
                    + ((self.root / "native-seeds.csv",) if hasattr(self.p, "seeds") else ()),
                    cpu=True,
                )
            ]


def retryable(root):
    """Only logs and plan metadata may be left by the failed first stage."""
    for entry in root.iterdir():
        if entry.name in (".experiment.lock", "experiment.json"):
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
    plan = options(args, previous, retry=retry)
    if expected is not None:
        require(plan.labels == expected, "Worker labels differ from the dispatch")
    runner = Runner(args.run, args.gpus, args.stages, args.dry_run, args.resume, wait=args.wait_for_gpu)
    workflow = Experiment(runner, plan)
    if not args.dry_run:
        if previous is None:
            require(
                "data" in args.stages
                and not any(p.name != ".experiment.lock" for p in args.run.iterdir()),
                "Start with data or prepare in a fresh run directory",
            )
        if previous is None or retry:
            atomic_json(path, vars(plan))
        runner.state.mkdir(exist_ok=True)
        if workflow.zju:
            for key in ("classifier", "detector"):
                template = runner.state / (key + ".json")
                if template.exists() and not retry:
                    require(read(template) == getattr(plan, key), f"Changed {key} protocol")
                else:
                    atomic_json(template, getattr(plan, key))
    for stage in STAGES[: STAGES.index(args.stages[-1]) + 1]:
        workflow.process(stage)


def execute(args, expected=None):
    if args.dry_run:
        run(args, expected)
    else:
        with locked(args.run / ".experiment.lock"):
            run(args, expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument(
        "--export-workers", type=int, help="Write a portable dispatch.json for N machines and exit"
    )
    p.add_argument("--plan", type=Path, help="Use dispatch.json with --worker INDEX/COUNT")
    p.add_argument("--stages", default="prepare,train,render,eval,report", help="prepare = data,cache")
    p.add_argument("--gpus", default="0")
    p.add_argument("--wait-for-gpu", type=float, default=0, metavar="MINUTES")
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
        type=int,
        help="Minimum foreground pixels at 256px (default 1)",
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
    p.add_argument("--mask-policy", choices=["strict", "valid", "cycle"])
    a = p.parse_args()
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
            collect(a.run, a.collect, allow_partial=a.allow_partial)
        return
    if a.categories:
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
        for name in partition(a.run, names, a.worker, a.dry_run):
            item = argparse.Namespace(**vars(a))
            item.run = a.run / name
            item.category = name
            if "data" in item.stages and not (item.run / "experiment.json").exists():
                item.resume = False
            try:
                execute(item, expected.get(name))
            except (ValueError, RuntimeError, OSError) as exc:
                if not a.keep_going or a.dry_run:
                    raise
                failures[name] = str(exc)
                atomic_json(
                    a.run
                    / (
                        "batch-failures-" + a.worker.split("/")[0] + ".json"
                        if a.worker != "0/1"
                        else "batch-failures.json"
                    ),
                    failures,
                )
        if "report" in a.stages and not a.dry_run:
            index, count = map(int, a.worker.split("/"))
            path = package(a.run, index, failures=failures)
            print(f"Worker bundle {path}")
            if count == 1 and (not failures or a.allow_partial):
                collect(a.run, [path], allow_partial=a.allow_partial)
        if failures:
            raise RuntimeError(f"Failed categories: {list(failures)}. See batch-failures*.json")
    else:
        require(a.worker == "0/1", "--worker needs --categories")
        execute(a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        raise SystemExit(1)
