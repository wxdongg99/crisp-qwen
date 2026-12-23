"""Read training-only probe outputs immediately before and after *real* AdamW steps."""

import argparse
from collections import deque
import importlib.util
from pathlib import Path
import time

import numpy as np
from crisp_qwen.core.io import atomic_json, read, require, staged_dir, locked
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import FIX_SHA, FILE
from research.t2i.t2i_gain_bank import (
    BATCH,
    END,
    SEEDS,
    TIMES,
    NOISE,
    batches,
    windows,
    loader_sources,
    training_bank,
)
from research.t2i.t2i_resume import Shuffle, fingerprint, runtime_rng, seal, verify_state
from research.t2i.train_t2i_mask import SOURCE_SHA, TRAINER, WEIGHTS, command
from research.t2i.t2i_validation import velocity_error, evaluating

CHUNK = 32


class NoiseCapture:
    """Observe only the official trainer module's random-noise draw, preserving the RNG sequence."""

    def __init__(self, torch, observer):
        self.torch, self.observer = torch, observer

    def __getattr__(self, k):
        return getattr(self.torch, k)

    def randn_like(self, x, *a, **kw):
        noise = self.torch.randn_like(x, *a, **kw)
        if self.observer.measuring:
            self.observer.target = (noise - x).detach()
        return noise


class Observer:
    include_full_batches = False
    extra_code = ()
    conditions = ()
    remap = None
    checkpoint_extra = None
    extra_files = ()

    def __init__(self, root, job, seed, total):
        self.seed, self.job, self.total = seed, job, total
        self.stride = 10 if job["dense"] else 50
        self.steps = 10 if job["dense"] else 100
        self.queue = deque()
        self.active = False
        self.measuring = False
        self.trace = []
        self.trials = []
        self.records = {}
        self.root = root
        self.meta = read(root / "bank/lora-meta.json")

    def attach(self, net, optimizer, dataset, folder):
        import torch

        require(isinstance(optimizer, torch.optim.AdamW), "Not AdamW")
        self.net = net
        self.params = [p for p in net.parameters() if p.requires_grad]
        require(
            len(self.params) == 256
            and all(x.dtype == torch.bfloat16 and x.numel() == 16384 for x in self.params),
            "LoRA configuration changed",
        )
        self.folder = folder
        self.sources = loader_sources(self.job, dataset)
        self.expected = batches(len(self.sources), self.seed, self.total)
        self.schedule = windows(self.expected, self.sources, len(self.job["ids"]), self.stride)
        self.bank = training_bank(self.root, self.job)
        require(len(self.schedule) > 0, "No eligible updates")
        self.target = None
        self.batch = None
        self.active = True
        self.measuring = 1 in self.schedule
        self.handles = [
            net.register_forward_pre_hook(self.capture, with_kwargs=True),
            optimizer.register_step_pre_hook(self.before),
            optimizer.register_step_post_hook(self.after),
        ]
        self.started = time.monotonic()

    def capture(self, model, args, kw):
        import torch

        if model.training and torch.is_grad_enabled():
            self.times = kw["timestep"].detach()
            if self.measuring:
                require(kw["encoder_hidden_states_mask"] is None, "Unexpected text padding")
                self.batch = (
                    kw["hidden_states"].detach(),
                    kw["encoder_hidden_states"].detach(),
                    self.times,
                )

    def evaluate(self):
        import torch

        prompt, x, y, t = self.bank
        with evaluating(self.net):
            errors = [
                velocity_error(self.net, prompt, (a, b, c, None)).mean(1)
                for a, b, c in zip(x.split(CHUNK), y.split(CHUNK), t.split(CHUNK))
            ]
            return torch.cat(errors).reshape(len(NOISE), len(self.job["ids"]), len(TIMES))

    def before(self, opt, args, kw):
        if not self.measuring:
            return
        import torch

        torch.cuda.synchronize()
        self.start = time.monotonic()
        require(self.batch is not None and self.target is not None, "Missed training target")
        self.old = [p.detach().clone() for p in self.params]
        self.rng = runtime_rng()
        self.pre = self.evaluate()
        torch.cuda.synchronize()
        self.overhead = time.monotonic() - self.start

    def after(self, opt, args, kw):
        if not self.measuring:
            return
        import torch

        torch.cuda.synchronize()
        tic = time.monotonic()
        post = self.evaluate()
        torch.cuda.synchronize()
        probe_time = self.overhead + time.monotonic() - tic
        s = len(self.trace) + 1
        x, prompt, t = self.batch
        with evaluating(self.net):
            exact = velocity_error(self.net, prompt[:1], (x, self.target, t, None)).mean().item()
            delta = (
                torch.stack(
                    [(p.float() - q.float()).square().sum() for p, q in zip(self.params, self.old)]
                )
                .sum()
                .sqrt()
                .item()
            )
            require(int(opt.state[self.params[0]]["step"]) == s and delta > 0, "Skipped optimizer step")
        require(self.rng == runtime_rng(), "Probe consumed training RNG")
        self.trials.append(
            dict(
                step=s,
                end=self.schedule[s],
                before=self.pre.cpu().tolist(),
                after=post.cpu().tolist(),
                delta=delta,
                batch_after=exact,
                seconds=probe_time,
                total_seconds=self.overhead + time.monotonic() - tic,
            )
        )
        self.batch = self.target = self.old = self.pre = None

    def log(self, values, step):
        import torch
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file

        require(self.queue and step == len(self.trace) + 1, "Unexpected loader position")
        ids = self.queue.popleft()
        require(ids == self.expected[step - 1], "Sample order changed")
        src = [self.sources[i] for i in ids]
        mse = values["loss"]
        require(np.isfinite(mse) and values["lr"] == 1e-4, "Invalid update")
        self.trace.append(
            dict(
                step=step,
                indices=ids,
                src=src,
                t=(self.times.float() * 1000).round().int().tolist(),
                mse=mse,
            )
        )
        if self.measuring:
            rec = self.trials[-1]
            require(
                rec["step"] == step
                and (self.include_full_batches or len(set(src)) < len(self.job["ids"])),
                "Unexpected measurement",
            )
            rec.update(used=sorted(set(src)), batch_before=mse)
        self.measuring = step + 1 in self.schedule
        if step % self.steps == 0:
            state = get_peft_model_state_dict(self.net)
            weights = {"transformer." + k: v.detach().cpu().contiguous() for k, v in state.items()}
            require(len(weights) == 256, "Incomplete LoRA")
            with staged_dir(self.folder / "snapshots" / str(step)) as d:
                save_file(weights, str(d / WEIGHTS), metadata=self.meta)
                self.records[str(step)] = digest(d / WEIGHTS)
        if step % 100 == 0 or step == self.total:
            self.flush(step)
            print(
                "OBSERVED",
                self.job["group"],
                self.seed,
                step,
                len(self.trials),
                round(time.monotonic() - self.started, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )

    def flush(self, s):
        atomic_json(
            self.folder / "trace.json",
            dict(seed=self.seed, index=self.job["index"], sources=self.sources, updates=self.trace),
        )
        atomic_json(
            self.folder / "signals.json",
            dict(
                seed=self.seed,
                index=self.job["index"],
                group=self.job["group"],
                weights=self.records,
                step=s,
                ids=self.job["ids"],
                signals=self.trials,
            ),
        )


def instrument(module, observer, folder, key):
    import torch

    cursor = Shuffle(key)
    module.torch = NoiseCapture(torch, observer)
    collate = module.collate_fn

    class Sampler(cursor.wrap(module.BucketBatchSampler)):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            if self.drop_last:
                observer.dataset = self.dataset

        def __iter__(self):
            if not self.drop_last or observer.remap is None:
                yield from super().__iter__()
                return
            offset = cursor.pending[0] if cursor.pending else 0
            for position, batch in enumerate(super().__iter__(), offset):
                # Accelerate can prefetch the next batch. Use the absolute sampler
                # position, not the last logged optimizer step.
                yield observer.remap(cursor.epoch * len(self) + position, batch)

    def tracked(*args, **kw):
        batch = collate(*args, **kw)
        if observer.active:
            observer.queue.append(list(map(int, batch["indices"])))
        return batch

    class Measured(module.Accelerator):
        def prepare_model(self, model, *args, **kw):
            self.denoiser = super().prepare_model(model, *args, **kw)
            return self.denoiser

        def prepare_optimizer(self, opt, *args, **kw):
            self.adam = opt
            return super().prepare_optimizer(opt, *args, **kw)

        def init_trackers(self, *args, **kw):
            super().init_trackers(*args, **kw)
            require(self.num_processes == 1, "Single-device trainer expected")
            observer.attach(self.unwrap_model(self.denoiser), self.adam, observer.dataset, folder)

        def log(self, values, step=None, **kw):
            if "loss" in values:
                observer.log(values, step)
            return super().log(values, step=step, **kw)

        def save_state(self, output_dir):
            step = int(Path(output_dir).name.split("-")[-1])
            require(step == observer.total, "Unexpected snapshot")
            with staged_dir(Path(output_dir)) as tmp:
                super().save_state(str(tmp))
                if observer.checkpoint_extra is not None:
                    observer.checkpoint_extra(tmp, step)
                seal(cursor, tmp, step, {}, runtime_rng())
                verify_state(tmp, step, key)

    module.BucketBatchSampler = Sampler
    module.collate_fn = tracked
    module.Accelerator = Measured


def run(root, model, i, seed, pilot=False, *, observer_cls=Observer, total_steps=END):
    import torch
    from safetensors.torch import load_file

    job = read(root / "bank/plan.json")[i]
    src = root / "inputs/split" / job["group"]
    require(
        i == job["index"] and digest(TRAINER) == SOURCE_SHA and digest(model / "vae" / FILE) == FIX_SHA,
        "Training environment changed",
    )
    require({p.name: digest(p) for p in src.iterdir()} == job["files"], "Changed training sources")
    spec = importlib.util.spec_from_file_location("gain_trainer", TRAINER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    total = 100 if pilot else total_steps
    folder = root / ("pilot" if pilot else "train") / f"{seed}-{i}"
    (folder / "snapshots").mkdir(parents=True, exist_ok=False)
    argv = command(model, src, folder, 256, total, seed, total)
    cfg = mod.args = mod.parse_args(argv[3:])
    require(
        cfg.train_batch_size == BATCH
        and cfg.cache_latents
        and not cfg.validation_prompt
        and not cfg.caption_dropout
        and not cfg.random_flip
        and cfg.dataloader_num_workers == 0
        and cfg.gradient_accumulation_steps == 1,
        "Changed recipe",
    )
    observer = observer_cls(root, job, seed, total)
    key = fingerprint(
        [
            job,
            seed,
            total,
            SOURCE_SHA,
            digest(Path(__file__)),
            digest(root / "research/t2i/t2i_gain_bank.py"),
            *(digest(f) for f in observer.extra_code),
            *observer.conditions,
        ]
    )
    instrument(mod, observer, folder, key)
    atomic_json(
        folder / "launch.json",
        dict(
            key=key,
            device=torch.cuda.get_device_name(),
            seed=seed,
            trainer=SOURCE_SHA,
            index=i,
            argv=argv,
        ),
    )
    mod.main(cfg)
    state = folder / f"checkpoint-{total}"
    verify_state(state, total, key)
    opt = torch.load(state / "optimizer.bin", map_location="cpu", weights_only=True)
    require(
        len(opt["state"]) == 256 and {int(x["step"]) for x in opt["state"].values()} == {total},
        "Incomplete AdamW state",
    )
    end = load_file(str(folder / "snapshots" / str(total) / WEIGHTS))
    export = load_file(str(folder / WEIGHTS))
    require(
        len(observer.trace) == total
        and len(observer.trials) == len(observer.schedule)
        and end.keys() == export.keys()
        and all(torch.equal(end[k], export[k]) for k in end),
        "Trace or snapshot mismatch",
    )
    atomic_json(
        folder / "done.json",
        dict(
            key=key,
            steps=total,
            train_seconds=time.monotonic() - observer.started,
            probes=len(observer.trials),
            files={
                k: digest(folder / k)
                for k in ("trace.json", "signals.json", "launch.json", WEIGHTS, *observer.extra_files)
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    with locked(a.root / "logs" / f"{a.seed}-{a.index}.lock"):
        run(a.root.resolve(), a.model.absolute(), a.index, a.seed, a.pilot)
