"""Measure compute overhead in paired identical synthetic training loops on real support latents."""

import argparse
from pathlib import Path
import time

import numpy as np
from crisp_qwen.core.io import read, atomic_json, require
from research.t2i.t2i_gain_bank import training_bank, BATCH
from research.t2i.t2i_gain_train import CHUNK
from research.t2i.t2i_validation import velocity_error, evaluating
from crisp_qwen.generation.qwen.vae import default_model


def fixed_batches(latent, count):
    """Four rows from two sources ensure at least one non-batch template, even on Grid."""
    import torch

    rng = torch.Generator(device="cuda").manual_seed(29511)
    for j in range(count):
        ids = [j % len(latent), (j + 1) % len(latent)]
        z = latent[ids * 2]
        eps = torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=rng)
        t = torch.randint(1, 1001, (BATCH,), device=z.device, generator=rng) / 1000
        sigma = t.to(z.dtype)[:, None, None, None, None]
        x = ((1 - sigma) * z + sigma * eps).flatten(2).transpose(1, 2)
        yield (x, eps - z, t, None), ids


def timing(model, params, initial, bank, batches, mode, every=1):
    import torch

    with torch.no_grad():
        for p, v in zip(params, initial):
            p.copy_(v)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    prompt, tokens, target, times = bank
    n = len(tokens) // 16
    model.train()

    def forward(b):
        return velocity_error(model, prompt, b).mean().float()

    def check(used, idx):
        # Same noisy inputs on the two sides. The deployment variant only evaluates 2 x 2 x 4 rows.
        with evaluating(model):
            if mode == "one":
                rest = [q for q in range(n) if q not in used]
                i = (idx % 4) * (4 * n) + 4 * rest[idx % len(rest)] + (idx // 4) % 4
                x, y, t = tokens[i : i + 1], target[i : i + 1], times[i : i + 1]
            elif mode == "lean":
                rest = [q for q in range(n) if q not in used]
                ids = [used[idx % len(used)], rest[idx % len(rest)]]
                ix = [a * 4 * n + i * 4 + j for a in range(2) for i in ids for j in range(4)]
                x, y, t = tokens[ix], target[ix], times[ix]
            else:
                x, y, t = tokens, target, times
            return torch.cat(
                [
                    velocity_error(model, prompt, (a, b, c, None)).mean(1)
                    for a, b, c in zip(x.split(CHUNK), y.split(CHUNK), t.split(CHUNK))
                ]
            )

    cached = None
    runs = []
    losses = []
    for j, (batch, used) in enumerate(batches):
        torch.cuda.synchronize()
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        before = forward(batch)
        before.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        sample = mode != "none" and (j < 3 or (j - 2) % every == 0)
        idx = j if every == 1 or j < 3 else (j - 2) // every - 1
        if sample:
            left = check(used, idx) if cached is None else cached
        opt.step()
        if sample:
            right = check(used, idx)
            if mode == "rolling":
                cached = right
            batch_after = before.detach()
            if mode != "one":
                with evaluating(model):
                    batch_after = forward(batch)
            require(
                torch.isfinite(left - right).all().item() and torch.isfinite(batch_after).item(),
                "Bad probe",
            )
        torch.cuda.synchronize()
        runs.append(time.monotonic() - start)
        losses.append(before.item())
    return np.asarray(runs[3:]), losses, torch.cat([p.detach().flatten() for p in params])


def build_model(model, checkpointing):
    import torch
    from peft import LoraConfig
    from diffusers import QwenImage21Pipeline

    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).cuda()
    net.add_adapter(
        LoraConfig(
            r=4,
            lora_alpha=4,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    if checkpointing:
        net.enable_gradient_checkpointing()
    params = [p for p in net.parameters() if p.requires_grad]
    require(len(params) == 256 and {p.dtype for p in params} == {torch.bfloat16}, "Mismatched LoRA")
    init = [p.detach().clone() for p in params]
    return net, params, init


def run(args):
    import torch
    from safetensors.torch import load_file

    require(
        args.count > 0
        and args.every > 0
        and (args.every == 1 or (args.windows and args.count % args.every == 0)),
        "Subsampling requires --windows and complete sampling intervals",
    )
    net, params, init = build_model(args.model, args.checkpointing)
    jobs = read(args.root / "bank/plan.json")
    for i in args.indices:
        job = jobs[i]
        bank = training_bank(args.root, job)
        z = load_file(str(args.root / f"bank/{i}.safetensors"), device="cuda")["latent"]
        b = list(fixed_batches(z, 3 + args.count))
        row = dict(
            index=i,
            group=job["group"],
            n=len(z),
            device=torch.cuda.get_device_name(),
            warmup=3,
            checkpointing=args.checkpointing,
            count=args.count,
        )
        experiments = ("one", "rolling") if args.windows else ("lean", "full")
        if args.every > 1:
            experiments = ("one",)
        for mode in ("none", *experiments, "control"):
            torch.cuda.reset_peak_memory_stats()
            times, losses, end = timing(
                net, params, init, bank, b, "none" if mode == "control" else mode, args.every
            )
            if mode == "none":
                reference = losses, end
            else:
                require(
                    losses == reference[0] and torch.equal(end, reference[1]),
                    "Probe changed optimizer trajectory",
                )
            row[mode] = times.tolist()
            if args.windows:
                row[mode + "_MiB"] = torch.cuda.max_memory_allocated() / 2**20
            print(i, mode, float(np.median(times)), flush=True)
        base = float(np.median(row["none"] + row["control"]))
        if args.every > 1:
            # Include every update in the interval. A median over individual steps would hide sparse work.
            cost = np.mean(row["none"] + row["control"])
            row.update(
                baseline=cost,
                every=args.every,
                one_pct=100 * (np.mean(row["one"]) / cost - 1),
                exact=True,
            )
            atomic_json(args.root / f"checks/interval-{args.every}-{i}.json", row)
            continue
        if args.windows:
            row.update(
                baseline=base,
                rolling_pct=100 * (np.median(row["rolling"]) / base - 1),
                one_pct=100 * (np.median(row["one"]) / base - 1),
                exact=True,
            )
        else:
            row.update(
                baseline=base,
                full_pct50=2 * (np.median(row["full"]) / base - 1),
                full_pct10=10 * (np.median(row["full"]) / base - 1),
                lean_pct200=0.5 * (np.median(row["lean"]) / base - 1),
                exact=True,
            )
        atomic_json(args.root / f"checks/bench-{i}.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--model", default=default_model())
    p.add_argument("--count", type=int, default=9)
    p.add_argument(
        "--windows", action="store_true", help="Time cached full and a single-pair lower-cost variant"
    )
    p.add_argument(
        "--every", type=int, default=1, help="Measure one-pair probes every N updates in --windows mode"
    )
    p.add_argument("--checkpointing", action="store_true")
    run(p.parse_args())
