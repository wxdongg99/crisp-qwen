"""Frozen fabric layout and checks specific to ZJU."""

from crisp_qwen.core.io import read, require, CONFIGS
from crisp_qwen.core.job import flags, Job, path_option
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.data.zju.protocol import bank_plan, DEFAULT_BANK

UNIT_FORMAT = "fabric"
SCRIPTS = ("zju_pairs", "zju_maskbank", "zju_probe_data", "check_zju_cohort")


def configure(config, args, *, initial, current):
    spec = config["spec"]
    base = bank_plan()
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


def units(root, plan):
    return {"zju": root}


def cohort(ctx, source=False):
    p = ctx.p
    name = p.method if source else "bank"
    check = ctx.root / "checks" / (name + ".json")
    opts = flags(native=p.native, small=p.root, data=ctx.root / "data", output=check)
    if source:
        opts += flags(set=ctx.dest, control=ctx.scores / "cls/inputs/base.npy")
    return Job("check-" + name, "check_zju_cohort.py", opts, (check,), cpu=True)


def jobs(self):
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
    yield [Job("normal", "zju_probe_data.py", normal, (pilot / "probe",), cpu=True), cohort(self)]
