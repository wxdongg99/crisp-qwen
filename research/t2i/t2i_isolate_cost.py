"""Paired cost of monitoring an isolated template at quarter-block endpoints."""

from pathlib import Path
import argparse
import time
import numpy as np
from crisp_qwen.core.io import read, atomic_json, require
from research.t2i.t2i_gain_bank import training_bank, BATCH, TIMES
from research.t2i.t2i_isolate_train import rotation, order, SPANS
from research.t2i.t2i_gain_cost import build_model
from research.t2i.t2i_window_spectrum import spectral
from research.t2i.t2i_validation import velocity_error, evaluating

UPDATES = 200
WARM = 3


def fixed(z, job, span, seed):
    import torch

    n = len(z)
    ids = list(range(n)) * ((len(job["files"]) - 1) // n)
    sequence = order(job, seed, span, ids, UPDATES)
    holds = rotation(job, seed, span, UPDATES)
    rng = torch.Generator(device="cuda").manual_seed(seed + 4700)
    for j, batch in enumerate(sequence[:WARM] + sequence):
        used = [ids[k] for k in batch]
        h = holds[max(0, j - WARM) if j >= WARM else j]
        require(h not in used, "Illegal timing sample")
        clean = z[used]
        eps = torch.randn(clean.shape, dtype=z.dtype, device=z.device, generator=rng)
        t = torch.randint(1, 1001, (BATCH,), device=z.device, generator=rng) / 1000
        sigma = t.to(z.dtype)[:, None, None, None, None]
        x = ((1 - sigma) * clean + sigma * eps).flatten(2).transpose(1, 2)
        yield (x, eps - clean, t, None), h


def ranks(params):
    import torch

    a, b = [
        torch.stack([p.detach() for p in params if p.shape[dim] == 4]).cpu().double().numpy()
        for dim in (0, 1)
    ]
    require(a.shape == (128, 4, 4096) and b.shape == (128, 4096, 4), "Unexpected factors")
    return float(spectral((a, b))[0].mean())


def loop(model, params, initial, bank, data, span, monitored):
    import torch

    with torch.no_grad():
        for p, v in zip(params, initial):
            p.copy_(v)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    prompt, tokens, target, times = bank
    model.train()
    elapsed = []
    losses = []
    q = []
    aux = []
    overhead = []

    def probe(h):
        sl = slice(h * len(TIMES), (h + 1) * len(TIMES))
        with evaluating(model):
            q.append(
                velocity_error(model, prompt, (tokens[sl], target[sl], times[sl], None))
                .mean(1)
                .cpu()
                .tolist()
            )

    for j, (batch, h) in enumerate(data, 1 - WARM):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if monitored and j > 0 and (j - 1) % span == 0:
            start_probe = time.perf_counter()
            probe(h)
            overhead.append(time.perf_counter() - start_probe)
        opt.zero_grad(set_to_none=True)
        loss = velocity_error(model, prompt, batch).mean().float()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        if monitored and j > 0 and (j == 10 or j % (span // 4) == 0):
            start_probe = time.perf_counter()
            if j == 10 or j % span == 0:
                aux.append(ranks(params))
            if j % (span // 4) == 0:
                probe(h)
            overhead.append(time.perf_counter() - start_probe)
        elapsed.append(time.perf_counter() - start)
        losses.append(loss.item())
    if monitored:
        require(
            len(q) == 5 * UPDATES // span and len(aux) == UPDATES // span + 1 and np.isfinite(q).all(),
            "Bad monitor",
        )
    return (
        dict(times=elapsed[WARM:], hook=sum(overhead), probes=len(q), ranks=aux),
        losses,
        torch.cat([p.detach().flatten() for p in params]),
    )


def run(root, model, indices):
    import torch
    from safetensors.torch import load_file

    net, params, init = build_model(model, True)
    jobs = read(root / "bank/plan.json")
    for i in indices:
        job = jobs[i]
        bank = training_bank(root, job)
        z = load_file(str(root / f"bank/{i}.safetensors"), device="cuda")["latent"]
        for span in SPANS:
            out = root / f"checks/bench-{span}-{i}.json"
            if out.exists():
                continue
            data = list(fixed(z, job, span, 73))
            rows = []
            for label in ("before", "monitor", "after"):
                torch.cuda.reset_peak_memory_stats()
                a, b, c = loop(net, params, init, bank, data, span, label == "monitor")
                if not rows:
                    reference = b, c
                else:
                    require(b == reference[0] and torch.equal(c, reference[1]), "Nonidentical training")
                rows.append(dict(a, label=label, mib=torch.cuda.max_memory_allocated() / 2**20))
                print(i, span, label, sum(a["times"]), a["hook"], flush=True)
            base = np.mean([sum(rows[j]["times"]) for j in (0, 2)])
            monitored = sum(rows[1]["times"])
            atomic_json(
                out,
                dict(
                    index=i,
                    group=job["group"],
                    span=span,
                    updates=UPDATES,
                    device=torch.cuda.get_device_name(),
                    exact=True,
                    base_seconds=base,
                    measured_pct=100 * (monitored / base - 1),
                    paired_hook_pct=100 * rows[1]["hook"] / (monitored - rows[1]["hook"]),
                    rows=rows,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    run(**vars(p.parse_args()))
