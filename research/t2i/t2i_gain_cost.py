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


def timing(model, params, initial, bank, batches, mode):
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
            if mode == "lean":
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

    runs = []
    losses = []
    for j, (batch, used) in enumerate(batches):
        torch.cuda.synchronize()
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        before = forward(batch)
        before.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if mode != "none":
            left = check(used, j)
        opt.step()
        if mode != "none":
            right = check(used, j)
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


def run(args):
    import torch
    from safetensors.torch import load_file
    from peft import LoraConfig
    from diffusers import QwenImage21Pipeline

    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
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
    if args.checkpointing:
        net.enable_gradient_checkpointing()
    params = [p for p in net.parameters() if p.requires_grad]
    require(len(params) == 256 and {p.dtype for p in params} == {torch.bfloat16}, "Mismatched LoRA")
    init = [p.detach().clone() for p in params]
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
        for mode in ("none", "lean", "full", "control"):
            times, losses, end = timing(net, params, init, bank, b, "none" if mode == "control" else mode)
            if mode == "none":
                reference = losses, end
            else:
                require(
                    losses == reference[0] and torch.equal(end, reference[1]),
                    "Probe changed optimizer trajectory",
                )
            row[mode] = times.tolist()
            print(i, mode, float(np.median(times)), flush=True)
        base = float(np.median(row["none"] + row["control"]))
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
    p.add_argument("--checkpointing", action="store_true")
    run(p.parse_args())
