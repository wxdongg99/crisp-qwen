"""Torch-free generation plans for independent and routed LoRA deployments."""

from crisp_qwen.core.job import Job, flags


EDITOR = ("zju_lfp", "cache_zju_lfp", "train_zju_lfp", "verify_lfp_training", "zju_cfg")


class Independent:
    dataset_module = "adapters.product"
    scripts = (*EDITOR, "anomaly_data")

    def __init__(self, ctx):
        self.root, self.p, self.jobs, self.dest = ctx.root, ctx.p, ctx.jobs, ctx.dest

    def targets(self):
        for label, unit in self.jobs.items():
            yield label, unit / "train", "adapter", flags(name="adapter")

    def runs(self):
        return ["adapter"]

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
        for label, root, target, suffix in self.targets():
            args = flags(root=root, steps=self.p.steps, tune="lora", objective="global")
            args += suffix
            train.append(
                Job("train-" + label, "train_zju_lfp.py", args, (root / target,), resume=root / target)
            )
        yield train
        for label, job in self.jobs.items():
            root = job / "train"
            runs = self.runs()
            check = flags(root=root, pilot=job / "pilot", through=self.p.steps, runs=runs)
            outputs = (root / "audit-runs.json", root / "validation-runs.csv")
            audits.append(Job("audit-" + label, "verify_lfp_training.py", check, outputs, cpu=True))
        yield audits

    def render(self):
        p = self.p
        common = flags(full=True, scales=p.scale, steps=p.render_steps, batch=p.batch)
        setting = f"cfg-{p.scale:g}"
        renders, export = self.render_jobs(p, common, setting)
        yield renders
        yield [export]

    def render_jobs(self, p, common, setting):
        renders = []
        for label, job in self.jobs.items():
            out = job / "render"
            ckpt = job / f"train/adapter/step-{p.steps:05d}"
            args = flags(checkpoint=ckpt, data=job / "data", dest=out) + common
            renders.append(Job("render-" + label, "zju_cfg.py", args, (out,), resume=out))
        export = Job("export", "anomaly_data.py", ("export", self.root), (self.dest,), cpu=True)

        return renders, export


class Routed(Independent):
    dataset_module = "adapters.fabric"
    scripts = (*EDITOR, "zju_sets")

    def targets(self):
        for label in self.p.labels:
            yield label, self.root / "train", label, flags(pattern=label)

    def runs(self):
        return self.p.labels

    def render_jobs(self, p, common, setting):
        renders = []
        source = flags(data=self.root / "data", pattern_root=self.root / "train", pattern_step=p.steps)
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

        return renders, export
