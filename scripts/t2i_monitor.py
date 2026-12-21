"""Single-worker bridge from the pinned DreamBooth trainer to held-out T2I loss."""

import argparse
import importlib.util
from pathlib import Path
from statistics import mean

from t2i_validation import build_cache, summary, validate
from train_t2i_mask import TRAINER, SOURCE_SHA
from zju_common import atomic_save, digest, read, require, write_csv


def monitored_accelerator(base, schedule, inputs, ids, output):
    """Inject only into the isolated trainer module. Use Accelerate's public model/log methods."""

    class MonitoredAccelerator(base):
        def prepare_model(self, model, *args, **kwargs):
            require(self.num_processes == 1, "Launch one process per mask model")
            self.denoiser = super().prepare_model(model, *args, **kwargs)
            return self.denoiser

        def init_trackers(self, *args, **kwargs):
            super().init_trackers(*args, **kwargs)
            self.history = []
            self.interval = []
            super().log(self.measure(0), step=0)

        def measure(self, step):
            stats = summary(validate(self.denoiser, inputs), ids)
            train = mean(self.interval) if self.interval else None
            self.history.append(dict(step=step, train_loss=train, **stats))
            write_csv(output / "validation.csv", self.history)
            self.interval.clear()
            print(
                f"\nStep {step}  val_loss={stats['val_loss']:.8f}  masks={stats['images']}  draws={stats['draws']}",
                flush=True,
            )
            return dict(
                val_loss=stats["val_loss"],
                macro_val_loss=stats["macro_val_loss"],
                **{f"validation/{k}": stats[k] for k in ids},
            )

        def log(self, values, step=None, **kwargs):
            # The pinned trainer logs once per optimizer update (gradient accumulation is one).
            if "loss" in values:
                self.interval.append(values["loss"])
                if step in schedule:
                    values = {**values, **self.measure(step)}
            return super().log(values, step=step, **kwargs)

    return MonitoredAccelerator


def run(plan_path, label, argv):
    import gc
    import torch

    require(digest(TRAINER) == SOURCE_SHA, "Unexpected T2I trainer")
    spec = importlib.util.spec_from_file_location("mask_dreambooth", TRAINER)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    # DreamBoothDataset also reads this module-level namespace.
    args = trainer.args = trainer.parse_args(argv)
    plan = read(plan_path)
    require(
        args.gradient_accumulation_steps == 1 and not args.resume_from_checkpoint,
        "Expected a fresh mask run",
    )
    cache = plan_path.with_suffix(".pt")
    if not cache.exists():
        bank = build_cache(Path(plan["panel"]), args.pretrained_model_name_or_path, plan["manifest"])
        atomic_save(bank, cache)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    ids = plan["ids"]
    if label:
        ids = {label: ids[label]}
    bank = torch.load(cache, map_location="cpu", weights_only=True)
    require(all(len(bank[k][1]) == len(ix) for k, ix in ids.items()), "Bad validation cache")
    inputs = {
        k: (bank[k][0].cuda(), [tuple(t.cuda() for t in batch) for batch in bank[k][1]]) for k in ids
    }
    trainer.Accelerator = monitored_accelerator(
        trainer.Accelerator, plan["steps"], inputs, ids, Path(args.output_dir)
    )
    trainer.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Temporary validation job from train_t2i_mask.py")
    parser.add_argument("label", help="Active defect or an empty string for shared training")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    run(options.plan, options.label, options.trainer_args)
