"""Attach held-out loss and training-only alignment probes to one pinned DreamBooth worker."""

import argparse
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from statistics import mean

from research.t2i.t2i_validation import build_banks, on_device, summary, validate
from research.t2i.t2i_alignment import Trace, measure, first_signal
from research.t2i.train_t2i_mask import TRAINER, SOURCE_SHA
from research.t2i.t2i_ema import AdapterEMA
from research.t2i.t2i_resume import (
    Shuffle,
    fingerprint,
    runtime_rng,
    history,
    prefixes,
    seal,
    verify_state,
)
from crisp_qwen.core.tensors import atomic_save
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, staged_dir, write_csv


def monitored_accelerator(
    base,
    schedule,
    inputs,
    ids,
    output,
    *,
    probes=None,
    feature_steps=(),
    cursor=None,
    resume=None,
    ema_steps=None,
):
    """Inject only into the isolated trainer module. Use Accelerate's public model/log methods."""

    class MonitoredAccelerator(base):
        ema = None

        def prepare_optimizer(self, optimizer, *args, **kwargs):
            if ema_steps:
                self.raw_optimizer = optimizer
            return super().prepare_optimizer(optimizer, *args, **kwargs)

        def prepare_model(self, model, *args, **kwargs):
            require(self.num_processes == 1, "Launch one process per mask model")
            self.denoiser = super().prepare_model(model, *args, **kwargs)
            return self.denoiser

        def init_trackers(self, *args, **kwargs):
            super().init_trackers(*args, **kwargs)
            if ema_steps:
                self.ema = AdapterEMA(self.unwrap_model(self.denoiser), self.raw_optimizer)
            self.history = []
            self.interval = []
            self.traces = {key: Trace() for key in (probes or {})}
            self.alignment = []
            self.pending = None
            if resume is None:
                super().log(self.observe(0), step=0)
                return
            logs = resume["logs"]
            self.history = history(output, logs, "validation.csv")
            self.alignment = history(output, logs, "alignment.csv")
            upto = resume["step"]
            require(
                [r["step"] for r in self.history] == [s for s in schedule if s <= upto],
                "Missing validation history",
            )
            require(
                [(r["step"], r["group"]) for r in self.alignment]
                == [(s, k) for s in feature_steps if s <= upto for k in self.traces],
                "Missing alignment history",
            )
            if self.traces:
                # The freshly initialized LoRA still has zero output until load_state.
                measure(self.denoiser, probes, self.traces, 0)

        def save_state(self, output_dir):
            # The pinned trainer requests a save immediately BEFORE logging this update.
            require(cursor is not None and self.pending is None, "Out-of-order checkpoint")
            self.pending = Path(output_dir)

        def commit(self, step):
            import torch

            dest = self.pending
            require(dest == output / f"checkpoint-{step}", "Unmatched checkpoint request")
            require(not schedule or step in schedule, "Unflushed training interval")
            names = []
            if self.history:
                names.append("validation.csv")
            if self.alignment:
                names.append("alignment.csv")
            with staged_dir(dest) as folder:
                super().save_state(str(folder))
                if self.ema:
                    self.ema.save(folder, step)
                # Off-grid probes need just the preceding change vector, never all observations.
                if self.alignment and 0 < self.alignment[-1]["step"] < step:
                    torch.save(
                        {k: t.last.detach().cpu().clone() for k, t in self.traces.items()},
                        folder / "previous.pt",
                    )
                seal(cursor, folder, step, prefixes(output, names), runtime_rng())
            self.pending = None

        def load_state(self, input_dir):
            import torch

            require(
                resume is not None and Path(input_dir) == output / f"checkpoint-{resume['step']}",
                "Unexpected T2I resume",
            )
            super().load_state(input_dir)
            if self.ema:
                self.ema.restore(Path(input_dir), resume["step"])
            require(runtime_rng() == resume["rng"], "Global RNG restore failed")
            cpu = torch.get_rng_state()
            cursor.restore(Path(input_dir), resume["step"], lambda: torch.set_rng_state(cpu))
            if self.alignment:
                last = self.alignment[-1]["step"]
                if last == resume["step"]:
                    measure(self.denoiser, probes, self.traces, last)
                elif last:
                    previous = torch.load(
                        Path(input_dir) / "previous.pt", map_location="cpu", weights_only=True
                    )
                    for key, trace in self.traces.items():
                        require(previous[key].shape == trace.base.shape, "Changed probe dimensions")
                        trace.last = previous[key].to(trace.base)
            print(
                f"Restored step {resume['step']}, epoch {resume['epoch']}, batch offset {resume['offset']}/{resume['batches']}",
                flush=True,
            )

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
            with self.ema.applied() if self.ema else nullcontext():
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
                if self.ema:
                    require(self.ema.shadow.step == step, "AdamW and EMA steps differ")
                    if step == ema_steps and self.pending is None:
                        self.pending = output / f"checkpoint-{step}"
                if schedule:
                    self.interval.append(values["loss"])
                if step in schedule or step in feature_steps:
                    values = {**values, **self.observe(step)}
            result = super().log(values, step=step, **kwargs)
            if self.pending is not None:
                self.commit(step)
            return result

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
        args.gradient_accumulation_steps == 1
        and args.dataloader_num_workers == 0
        and args.seed is not None
        and args.cache_latents,
        "Shuffle recovery needs the single-device, seeded, cached T2I protocol",
    )
    identity = plan.get("identity") or fingerprint([plan["manifest"], plan["arm"], label, args.seed])
    cursor = Shuffle(identity)
    trainer.BucketBatchSampler = cursor.wrap(trainer.BucketBatchSampler)
    resume = None
    if args.resume_from_checkpoint:
        folder = Path(args.output_dir) / args.resume_from_checkpoint
        step = int(folder.name.split("-")[-1])
        require(
            0 < step < args.max_train_steps and args.resume_from_checkpoint == f"checkpoint-{step}",
            "Invalid resume step",
        )
        resume = verify_state(folder, step, identity)
    cache = plan_path.with_suffix(".pt")
    enabled = bool(plan["steps"] or plan["feature_steps"])
    if enabled and not cache.exists():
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
    bank = torch.load(cache, map_location="cpu", weights_only=True) if enabled else {}
    keys = plan.get("active_groups") or ([label] if label else list(plan["groups"]))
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
        cursor=cursor,
        resume=resume,
        ema_steps=plan.get("ema_steps"),
    )
    trainer.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Temporary validation job from train_t2i_mask.py")
    parser.add_argument("label", help="Active defect or an empty string for shared training")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    run(options.plan, options.label, options.trainer_args)
