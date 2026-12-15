"""Paired 8k Qwen-Image-2.1 LoRA experiment, with or without regional flow supervision."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline
from diffusers.training_utils import _collate_lora_metadata
from peft import get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file

from zju_flow import FlowStep, model_with_lora
from zju_lfp import digest, make_order

METRICS = ("objective", "global", "foreground", "background")


def snapshot(path, net, params, opt, step, config, metrics, history):
    dest = path / f"step-{step:05}"
    tmp = path / f".step-{step:05}-{os.getpid()}"
    tmp.mkdir()
    layers = {k: v.detach().bfloat16().cpu() for k, v in get_peft_model_state_dict(net).items()}
    if len(layers) != 256 or not all(v.isfinite().all() for v in layers.values()):
        raise ValueError("Invalid adapter")
    QwenImage21Pipeline.save_lora_weights(
        save_directory=str(tmp),
        transformer_lora_layers=layers,
        **_collate_lora_metadata({"transformer": net}),
    )
    adapter = tmp / "pytorch_lora_weights.safetensors"
    loaded = load_file(str(adapter))
    if not all(torch.equal(v, loaded["transformer." + k]) for k, v in layers.items()):
        raise ValueError("Adapter export mismatch")
    state = dict(
        config=config,
        step=step,
        trainable={k: p.detach().cpu() for k, p in params.items()},
        optimizer=opt.state_dict(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),
    )
    torch.save(state, tmp / "state.pt")
    receipt = dict(
        step=step,
        metrics=metrics,
        adapter_sha=digest(adapter),
        state_sha=digest(tmp / "state.pt"),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        history_length=len(history),
    )
    (tmp / "validation.json").write_text(json.dumps(receipt, indent=2))
    (tmp / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
    if dest.exists():
        raise FileExistsError(dest)
    tmp.rename(dest)
    tag = path / ".latest"
    tag.write_text(dest.name)
    tag.replace(path / "latest")
    print("saved", dest.name, receipt["adapter_sha"][:12], metrics["mean"], flush=True)


def restore(path, config, params, opt):
    d = path / (path / "latest").read_text().strip()
    receipt = json.loads((d / "validation.json").read_text())
    if (
        digest(d / "state.pt") != receipt["state_sha"]
        or digest(d / "pytorch_lora_weights.safetensors") != receipt["adapter_sha"]
    ):
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(d / "state.pt", map_location="cpu", weights_only=True)
    if state["config"] != config or state["trainable"].keys() != params.keys():
        raise ValueError("Changed schedule, cached data, weights or training configuration")
    for key, p in params.items():
        p.data.copy_(state["trainable"][key])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    history = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
    step = state["step"]
    assert step == len(history) == receipt["step"]
    assert len(opt.state) == len(params) and all(int(v["step"]) == step for v in opt.state.values())
    return history


def run(a):
    root = a.root
    out = root / a.name
    if Path(a.name).name != a.name or a.name in (".", ".."):
        raise ValueError("Use a run name")
    out.mkdir(exist_ok=a.resume)
    if a.resume and not (out / "latest").exists():
        raise ValueError("No committed snapshot")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.manual_seed(a.seed)
    viewpath = root / "inputs/views.json"
    views = json.loads(viewpath.read_text())
    rows = views["rows"]
    n = 24 * views["views"]
    assert len(rows) == n + 12
    assert all(r["split"] == "train" and 1 <= int(r["key"][-3:]) <= 6 for r in rows[:n])
    assert all(r["split"] == "val" and 7 <= int(r["key"][-3:]) <= 9 for r in rows[n:])
    assert len({r["key"] for r in rows[:n]}) == 24 and len({r["key"] for r in rows[n:]}) == 12
    features = root / "features.safetensors"
    with safe_open(features, framework="pt") as f:
        if f.metadata()["views_sha"] != digest(viewpath) or f.metadata()["model"] != a.model:
            raise ValueError("Cache and source mismatch")
    bank = load_file(str(features))
    if tuple(bank["target"].shape) != (n + 12, 256, 64):
        raise ValueError("Unexpected cache")
    order = make_order(24, views["views"], a.steps, a.seed)
    schedule = torch.randint(1000, (a.steps,), generator=torch.Generator().manual_seed(a.seed + 1)).tolist()
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(a.model, subfolder="scheduler")
    ts = sched.timesteps.cuda() / 1000
    sigmas = sched.sigmas.to("cuda", torch.bfloat16)
    assert sched.config.num_train_timesteps == 1000
    gen = torch.Generator(device="cuda")

    def data(i, t, seed):
        parts = [bank[k][i : i + 1].cuda() for k in ("condition", "target", "prompt", "mask")]
        noise = torch.randn(
            (1, 64, 256), device="cuda", dtype=torch.bfloat16, generator=gen.manual_seed(seed)
        ).transpose(1, 2)
        return parts + [noise, ts[t : t + 1], sigmas[t : t + 1]]

    def train_batch(j):
        return data(order[j], schedule[j], 10_000_000 * a.seed + j)

    net, params = model_with_lora(a.model)
    trainable = list(params.values())
    initial = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in trainable)).hexdigest()
    if a.optimizer == "muon":
        from zju_muon import LoRAMuon

        opt = LoRAMuon(trainable, lr=a.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=1e-4, fused=True)
    flow = FlowStep(net, bank, a.objective)
    config = dict(
        steps=a.steps,
        lr=a.lr,
        seed=a.seed,
        rank=8,
        alpha=8,
        optimizer="Muon" if a.optimizer == "muon" else "AdamW",
        wd=0.0001,
        objective=a.objective,
        smoke=a.smoke,
        model=a.model,
        initial=initial,
        cache_sha=digest(features),
        views_sha=digest(viewpath),
        schedule_sha=hashlib.sha256(json.dumps([order, schedule]).encode()).hexdigest(),
        noise="torch.cuda.Generator seed=10000000*seed+zero_based_step",
        validation_indices=[125, 375, 625, 875],
        torch_version=str(torch.__version__),
        eager=a.eager,
    )
    if a.optimizer == "muon":
        config["muon"] = {k: opt.defaults[k] for k in ("momentum", "nesterov", "ns_steps", "adjust_lr_fn")}
    if a.resume:
        history = restore(out, config, params, opt)
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        history = []
    print("ready", a.name, "initial", initial[:12], "resume", len(history), flush=True)
    if len(history) == a.steps:
        return
    flow.prepare(train_batch(len(history)), trainable, eager=a.eager)
    torch.cuda.empty_cache()

    @torch.no_grad()
    def validate():
        values = []
        net.eval()
        for i in range(n, n + 12):
            for j, t in enumerate(config["validation_indices"]):
                result = flow.compute(data(i, t, 700_000 + 4 * (i - n) + j), reference=True)
                values.append(dict(key=rows[i]["key"], index=t, **dict(zip(METRICS, result.tolist()))))
        net.train()
        avg = {k: sum(r[k] for r in values) / len(values) for k in METRICS}
        if not torch.isfinite(torch.tensor(list(avg.values()))).all():
            raise ValueError("Nonfinite validation")
        return dict(mean=avg, records=values)

    if not history and not a.smoke:
        base = validate()
        (out / "base.json").write_text(json.dumps(base, indent=2))
        print("base", base["mean"], flush=True)
    end = min(a.stop_after or a.steps, a.steps)
    start = len(history)
    begin = time.monotonic()
    for j in range(start, end):
        k = j + 1
        values = flow(train_batch(j))
        grad = torch.nn.utils.clip_grad_norm_(trainable, 1.0, foreach=True)
        values = torch.cat([values, grad[None]])
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"nonfinite step {k}")
        opt.step()
        i = order[j]
        record = dict(
            step=k,
            view=i,
            key=rows[i]["key"],
            index=schedule[j],
            **dict(zip((*METRICS, "grad"), values.tolist())),
        )
        history.append(record)
        if k % 50 == 0 or k == start + 1 or k == end:
            print(
                "step",
                k,
                "mean50",
                round(sum(x["objective"] for x in history[-50:]) / min(50, k), 6),
                "sec/step",
                round((time.monotonic() - begin) / (k - start), 4),
                "MiB",
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        if k == 120 or k % 1000 == 0 or k == end:
            metrics = validate() if not a.smoke else dict(mean={})
            snapshot(out, net, params, opt, k, config, metrics, history)
    print("completed", end, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--objective", choices=["global", "lfp"], required=True)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--smoke", action="store_true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(p.parse_args())
