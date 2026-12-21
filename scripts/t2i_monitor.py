"""Attach held-out loss and training-only alignment probes to one pinned DreamBooth worker."""

import argparse
import importlib.util
from pathlib import Path
from statistics import mean

from t2i_validation import build_banks, on_device, summary, validate
from t2i_alignment import Trace, measure, first_signal
from train_t2i_mask import TRAINER, SOURCE_SHA
from zju_common import atomic_save, digest, read, require, write_csv


def monitored_accelerator(base, schedule, inputs, ids, output, *, probes=None, feature_steps=()):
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
            self.traces = {key: Trace() for key in (probes or {})}
            self.alignment = []
            super().log(self.observe(0), step=0)

        def observe(self, step):
            metrics = self.measure(step) if step in schedule else {}
            if step in feature_steps:
                values = measure(self.denoiser, probes, self.traces, step)
                for key, row in values.items():
                    history = [v for v in self.alignment if v["group"] == key] + [row]
                    row["correlation_signal"] = int(first_signal(history, "corr", 0.98) == step)
                    row["joint_signal"] = int(first_signal(history, "joint") == step)
                    row["clean_rank_signal"] = int(first_signal(history, "clean_rank", 0.02) == step)
                    self.alignment.append(dict(group=key, **row))
                    metrics.update(
                        {
                            f"alignment/{key}/{k}": v
                            for k, v in row.items()
                            if k != "step" and v is not None
                        }
                    )
                    alerts = [name for name, v in row.items() if name.endswith("_signal") and v]
                    if alerts:
                        print(
                            f"Step {step} {key} observed {', '.join(alerts)} (diagnostic only)",
                            flush=True,
                        )
                write_csv(output / "alignment.csv", self.alignment)
            return metrics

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
                if schedule:
                    self.interval.append(values["loss"])
                if step in schedule or step in feature_steps:
                    values = {**values, **self.observe(step)}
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
        bank = build_banks(
            Path(plan["panel"]),
            args.pretrained_model_name_or_path,
            plan["manifest"],
            validation=bool(plan["steps"]),
            alignment=bool(plan["feature_steps"]),
            arm=plan["arm"],
        )
        atomic_save(bank, cache)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    bank = torch.load(cache, map_location="cpu", weights_only=True)
    keys = [label] if label else list(plan["groups"])
    ids = {k: plan["ids"][k] for k in keys} if plan["steps"] else {}
    inputs = on_device(bank["validation"], keys) if ids else {}
    require(all(len(inputs[k][1]) == len(v) for k, v in ids.items()), "Bad validation cache")
    probes = on_device(bank["alignment"], keys) if plan["feature_steps"] else {}
    trainer.Accelerator = monitored_accelerator(
        trainer.Accelerator,
        plan["steps"],
        inputs,
        ids,
        Path(args.output_dir),
        probes=probes,
        feature_steps=plan["feature_steps"],
    )
    trainer.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Temporary validation job from train_t2i_mask.py")
    parser.add_argument("label", help="Active defect or an empty string for shared training")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    run(options.plan, options.label, options.trainer_args)
