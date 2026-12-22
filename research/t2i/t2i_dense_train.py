"""Replay the pinned training sequence and publish lossless LoRA-only snapshots every ten steps."""

import argparse
import importlib.util
from collections import deque
from pathlib import Path
from research.t2i.train_t2i_mask import TRAINER, SOURCE_SHA, command, WEIGHTS
from research.t2i.t2i_resume import SAMPLER, Shuffle, fingerprint, runtime_rng, seal, verify_state
from crisp_qwen.core.io import require, read, atomic_json, staged_dir
from crisp_qwen.core.hashing import digest

STEPS = list(range(10, 1001, 10))
FOCUS = list(range(550, 751, 10))


def compare(live, archive):
    require(live and live.keys() == archive.keys(), "Missing adapter tensors")
    delta = total = count = 0
    for key, a in live.items():
        b = archive[key]
        require(a.shape == b.shape and a.dtype == b.dtype, "Adapter layout changed")
        diff = (a.float() - b.float()).abs()
        count += int((diff != 0).sum())
        delta = max(delta, float(diff.max()))
        total += a.numel()
    return dict(exact=count == 0, different=count, total=total, max_abs=delta)


def restore_batches(cursor, ref, step, rng):
    import torch

    def reset_cpu():
        torch.set_rng_state(rng["torch_manual_seed"])

    if (ref / SAMPLER).is_file():
        cursor.restore(ref, step, reset_cpu)
    else:
        cursor.legacy(step, reset_cpu)


def train(plan, idx, original, work, from_600=False):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from peft import get_peft_model_state_dict

    case = plan["cases"][idx]
    label = case["group"]
    proto = read(original / "protocol.json")
    folder = original / "inputs/split" / label
    require(
        digest(TRAINER) == SOURCE_SHA == proto["official"]
        and label in proto["labels"]
        and plan["seed"] == proto["seed"] == 23,
        "Training provenance",
    )
    archive = original / "train" / label

    def anchor(step):
        path = archive / f"checkpoint-{step}" / WEIGHTS
        require(digest(path) == case["sha"][str(step)], "Old weight changed")
        return path

    with safe_open(str(anchor(100)), framework="pt") as f:
        meta = f.metadata()
    begin, end = (600, 700) if from_600 else (0, 1000)
    if from_600:
        state = read(work / "checks/resume.json")[label]
        ref = anchor(begin).parent
        require(
            state["weight"] == digest(ref / WEIGHTS)
            and state["optimizer"] == digest(ref / "optimizer.bin"),
            "Start state changed",
        )
        work = work / "branch"
    job = work / "training" / label
    job.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("official_mask_trainer", TRAINER)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    argv = command((original / "model").absolute(), folder.absolute(), job.absolute(), 256, end, 23, 100)
    if from_600:
        (job / ref.name).symlink_to(ref.resolve(), target_is_directory=True)
        argv.extend(["--resume_from_checkpoint", ref.name])
    args = trainer.args = trainer.parse_args(argv[3:])
    require(
        args.dataloader_num_workers == 0
        and bool(args.resume_from_checkpoint) == from_600
        and args.gradient_accumulation_steps == 1,
        "Unexpected loader or optimizer",
    )
    atomic_json(
        job / "run.json",
        dict(
            case=case,
            argv=argv,
            metadata=digest(folder / "metadata.jsonl"),
            trainer=SOURCE_SHA,
            device=torch.cuda.get_device_name(),
        ),
    )
    batches = deque()
    collate = trainer.collate_fn
    tracking = False

    def tracked(*a, **kw):
        result = collate(*a, **kw)
        if tracking:
            batches.append([int(i) for i in result["indices"]])
        return result

    trainer.collate_fn = tracked

    identity = fingerprint(
        [
            case["panel"],
            label,
            SOURCE_SHA,
            args.seed,
            args.train_batch_size,
            digest(folder / "metadata.jsonl"),
        ]
    )
    cursor = Shuffle(identity)
    trainer.BucketBatchSampler = cursor.wrap(trainer.BucketBatchSampler)
    if from_600:
        if (ref / SAMPLER).is_file():
            verify_state(ref, begin, identity)
        # This experiment only accepts the archived, local Accelerate state.
        rng = torch.load(ref / "random_states_0.pkl", map_location="cpu", weights_only=False)

    class Recorder(trainer.Accelerator):
        def save_state(self, output_dir):
            dest = Path(output_dir)
            step = int(dest.name.split("-")[-1])
            require(step == begin + len(self.events) + 1, "Unexpected save boundary")
            with staged_dir(dest) as tmp:
                super().save_state(str(tmp))
                seal(cursor, tmp, step, {}, runtime_rng())

        def load_state(self, *a, **kw):
            import numpy as np
            import random

            super().load_state(*a, **kw)
            live = {
                "transformer." + k: v.detach().cpu()
                for k, v in get_peft_model_state_dict(self.unwrap_model(self.denoiser)).items()
            }
            require(compare(live, load_file(str(anchor(begin))))["exact"], "Initial weights differ")
            random.setstate(rng["random_state"])
            np.random.set_state(rng["numpy_random_seed"])
            torch.set_rng_state(rng["torch_manual_seed"])
            torch.cuda.set_rng_state_all(rng["torch_cuda_manual_seed"])
            require(
                torch.equal(torch.cuda.get_rng_state(), rng["torch_cuda_manual_seed"][0]),
                "GPU RNG mismatch",
            )
            require(self.num_processes == 1, "Single-device replay only")
            restore_batches(cursor, ref, begin, rng)
            atomic_json(
                job / "restore.json",
                dict(step=begin, files={p.name: digest(p) for p in ref.iterdir() if p.is_file()}),
            )

        def prepare_model(self, model, *a, **kw):
            self.denoiser = super().prepare_model(model, *a, **kw)

            def before(module, args, kwargs):
                self.times = kwargs["timestep"].detach()

            self.unwrap_model(self.denoiser).register_forward_pre_hook(before, with_kwargs=True)
            return self.denoiser

        def init_trackers(self, *a, **kw):
            nonlocal tracking
            super().init_trackers(*a, **kw)
            tracking = True
            self.events = []
            self.anchors = {}

        def clip_grad_norm_(self, *a, **kw):
            norm = super().clip_grad_norm_(*a, **kw)
            self.latest_norm = norm.detach()
            return norm

        def log(self, values, step=None, **kw):
            if "loss" in values:
                require(step == begin + len(self.events) + 1 and batches, "Missing update")
                event = dict(
                    step=step,
                    loss=values["loss"],
                    grad=float(self.latest_norm),
                    lr=values["lr"],
                    times=self.times.float().tolist(),
                    indices=batches.popleft(),
                )
                self.events.append(event)
                if step in STEPS:
                    net = self.unwrap_model(self.denoiser)
                    tensors = {
                        "transformer." + k: v.detach().contiguous().cpu()
                        for k, v in get_peft_model_state_dict(net).items()
                    }
                    require(
                        len(tensors) == 256 and len(event["indices"]) == len(event["times"]) == 4,
                        "Unexpected training layout",
                    )
                    reference = None
                    if step % 100 == 0:
                        reference = compare(tensors, load_file(str(anchor(step))))
                        self.anchors[step] = reference
                        atomic_json(job / "anchors.json", self.anchors)
                    dest = work / "weights" / label / str(step)
                    with staged_dir(dest) as tmp:
                        save_file(tensors, str(tmp / WEIGHTS), metadata=meta)
                        atomic_json(
                            tmp / "stage.json",
                            dict(
                                group=label,
                                step=step,
                                sha=digest(tmp / WEIGHTS),
                                reference=reference,
                                updates=self.events[-10:],
                            ),
                        )
                    print("DENSE", label, step, reference, flush=True)
            return super().log(values, step=step, **kw)

    trainer.Accelerator = Recorder
    trainer.main(args)
    checks = read(job / "anchors.json")
    require(len(checks) == (end - begin) // 100, "Incomplete replay")
    atomic_json(
        job / "complete.json",
        dict(group=label, matches=sum(r["exact"] for r in checks.values()), steps=(end - begin) // 10),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--from-600", action="store_true")
    a = p.parse_args()
    train(read(a.work / "plan.json"), a.index, a.original, a.work, a.from_600)
