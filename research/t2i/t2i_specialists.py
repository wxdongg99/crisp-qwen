"""Time-restricted updates for the pinned T2I LoRA trainer. The trainer itself is never edited."""

import argparse
import importlib.util
from pathlib import Path
from collections import deque
import random
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, locked
from research.t2i.train_t2i_mask import WEIGHTS, TRAINER, SOURCE_SHA, command
from research.t2i.t2i_dense_train import restore_batches, compare
from research.t2i.t2i_resume import Shuffle, fingerprint, seal, runtime_rng
from crisp_qwen.generation.qwen.vae import FIX_SHA, FILE

# Inclusive raw training times, initial and terminal update numbers.
CUTS = {"E": 250, "F": 375, "G": 500}
ARMS = {
    **{name: (1, cut - 1, 300, 800) for name, cut in CUTS.items()},
    "high": (500, 1000, 0, 300),
    "low": (1, 499, 0, 500),
}
EH = ("E", "high", "low")
FG = ("F", "G")
SEED = 23


def restrict(u, arm):
    """Uniform bin midpoints keep floor(1000*u) stable even at floating point boundaries."""
    lo, hi, _, _ = ARMS[arm]
    idx = (u * (hi - lo + 1)).floor() if hasattr(u, "floor") else np.floor(u * (hi - lo + 1))
    return (idx + (1000 - hi) + 0.5) / 1000


def route(method, t):
    require((method in CUTS or method == "H") and 0 < t <= 1000, "Unknown routing request")
    if method in CUTS:
        return method if t < CUTS[method] else "base"
    return "low" if t < 500 else "high"


def checked_parent(ref, task):
    import torch

    require(
        digest(ref / WEIGHTS) == task["weight"] and digest(ref / "optimizer.bin") == task["optimizer"],
        "Wrong 300-step state",
    )
    state = torch.load(ref / "optimizer.bin", map_location="cpu", weights_only=True)
    require(
        len(state["state"]) == 256 and {int(v["step"]) for v in state["state"].values()} == {300},
        "Wrong optimizer step",
    )
    require(
        all((ref / n).stat().st_size for n in ("scheduler.bin", "random_states_0.pkl")),
        "Missing RNG or schedule",
    )


def restore(accel, ref, cursor):
    import torch
    from safetensors.torch import load_file
    from peft import get_peft_model_state_dict

    live = {
        "transformer." + k: v.detach().cpu()
        for k, v in get_peft_model_state_dict(accel.unwrap_model(accel.denoiser)).items()
    }
    require(compare(live, load_file(str(ref / WEIGHTS)))["exact"], "Unrestored LoRA")
    require({int(v["step"]) for v in accel.optim.state.values()} == {300}, "Unrestored AdamW")
    # Trusted local Accelerate state from the original experiment.
    rng = torch.load(ref / "random_states_0.pkl", map_location="cpu", weights_only=False)
    random.setstate(rng["random_state"])
    np.random.set_state(rng["numpy_random_seed"])
    torch.set_rng_state(rng["torch_manual_seed"])
    torch.cuda.set_rng_state_all(rng["torch_cuda_manual_seed"])
    restore_batches(cursor, ref, 300, rng)


def instrument(module, arm, job, identity):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    from research.t2i.t2i_resume import SAMPLER, verify_state

    lo, hi, base, end = ARMS[arm]
    cursor = Shuffle(identity)
    module.BucketBatchSampler = cursor.wrap(module.BucketBatchSampler)
    density = module.compute_density_for_timestep_sampling
    collate = module.collate_fn
    batches = deque()
    trace = []
    started = False

    def restricted(**kw):
        require(kw["weighting_scheme"] == "none", "Unexpected density scheme")
        return restrict(density(**kw), arm)

    def tracked(*a, **kw):
        batch = collate(*a, **kw)
        if started:
            batches.append([int(i) for i in batch["indices"]])
        return batch

    class Observer(module.Accelerator):
        def prepare_model(self, model, *args, **kwargs):
            require(self.num_processes == 1, "Single GPU required")
            self.denoiser = super().prepare_model(model, *args, **kwargs)

            def hook(net, args, kw):
                self.times = kw["timestep"].detach()

            self.unwrap_model(self.denoiser).register_forward_pre_hook(hook, with_kwargs=True)
            return self.denoiser

        def prepare_optimizer(self, optimizer, *args, **kwargs):
            self.optim = super().prepare_optimizer(optimizer, *args, **kwargs)
            return self.optim

        def load_state(self, folder, *a, **kw):
            require(base == 300 and Path(folder).name == "checkpoint-300", "Unplanned resume")
            super().load_state(folder, *a, **kw)
            restore(self, Path(folder), cursor)
            atomic_json(
                job / "restored.json",
                dict(
                    step=300,
                    legacy=not (Path(folder) / SAMPLER).exists(),
                    state={f.name: digest(f) for f in Path(folder).iterdir() if f.is_file()},
                ),
            )

        def save_state(self, folder):
            require(Path(folder).name == f"checkpoint-{end}", "Unexpected checkpoint")
            super().save_state(folder)
            seal(cursor, Path(folder), end, {}, runtime_rng())
            verify_state(Path(folder), end, identity)

        def init_trackers(self, *args, **kw):
            nonlocal started
            super().init_trackers(*args, **kw)
            started = True

        def log(self, values, step=None, **kw):
            if "loss" in values:
                ts = (self.times.float() * 1000).round().int().tolist()
                require(
                    step == len(trace) + base + 1
                    and len(ts) == 4
                    and lo <= min(ts) <= max(ts) <= hi
                    and np.isfinite(values["loss"])
                    and values["lr"] == 1e-4,
                    "Invalid update",
                )
                trace.append(dict(step=step, t=ts, indices=batches.popleft(), mse=values["loss"]))
                if step % 100 == 0:
                    if step != end:
                        state = get_peft_model_state_dict(self.unwrap_model(self.denoiser))
                        weights = {
                            "transformer." + k: v.detach().contiguous().cpu() for k, v in state.items()
                        }
                        save_file(weights, str(job / f"step-{step}.safetensors"))
                    atomic_json(job / "updates.json", trace)
                    print("UPDATE", arm, step, flush=True)
            return super().log(values, step=step, **kw)

    module.Accelerator = Observer
    module.compute_density_for_timestep_sampling = restricted
    module.collate_fn = tracked
    return trace


def train(root, i, arm):
    import torch
    from safetensors.torch import load_file

    task = read(root / "plan/tasks.json")[i]
    g = task["group"]
    src = root / "inputs/split" / g
    require(task["index"] == i and digest(TRAINER) == SOURCE_SHA, "Trainer or task changed")
    require({p.name: digest(p) for p in src.iterdir()} == task["files"], "Wrong training split")
    require(digest(root / "model/vae" / FILE) == FIX_SHA, "Incorrect VAE")
    _, _, base, end = ARMS[arm]
    dest = root / "train" / str(i) / arm
    dest.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("specialist_mask_trainer", TRAINER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = command(root / "model", src, dest, 256, end, SEED, end)
    if base:
        parent = root.parent / task["source"] / "train" / g / "checkpoint-300"
        checked_parent(parent, task)
        (dest / "checkpoint-300").symlink_to(parent, target_is_directory=True)
        argv.extend(["--resume_from_checkpoint", "checkpoint-300"])
    args = module.args = module.parse_args(argv[3:])
    require(
        args.dataloader_num_workers == 0
        and args.gradient_accumulation_steps == 1
        and args.train_batch_size == 4
        and args.cache_latents
        and args.seed == SEED,
        "Training drift",
    )
    identity = fingerprint([arm, ARMS[arm], task, SOURCE_SHA, SEED])
    trace = instrument(module, arm, dest, identity)
    device = torch.cuda.get_device_name()
    atomic_json(
        dest / "launch.json",
        dict(task=i, group=g, arm=arm, identity=identity, argv=argv, device=device, trainer=SOURCE_SHA),
    )
    module.main(args)
    require(
        len(trace) == end - base and (not base or (dest / "restored.json").exists()),
        "Incomplete training",
    )
    ckpt = dest / f"checkpoint-{end}"
    require(
        compare(load_file(str(dest / WEIGHTS)), load_file(str(ckpt / WEIGHTS)))["exact"],
        "Export mismatch",
    )
    opt = torch.load(ckpt / "optimizer.bin", map_location="cpu", weights_only=True)
    require(
        len(opt["state"]) == 256 and {int(s["step"]) for s in opt["state"].values()} == {end},
        "Wrong final step",
    )
    atomic_json(
        dest / "complete.json",
        dict(
            group=g,
            index=i,
            arm=arm,
            identity=identity,
            seed=SEED,
            steps=len(trace),
            device=device,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            weight=digest(dest / WEIGHTS),
            optimizer=digest(ckpt / "optimizer.bin"),
            trace=digest(dest / "updates.json"),
            parent=task["weight"] if base else None,
            milestones={
                str(s): digest(dest / f"step-{s}.safetensors") for s in range(base + 100, end, 100)
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    with locked(a.work / "logs" / f"{a.index}-{a.arm}.lock"):
        train(a.work.resolve(), a.index, a.arm)
