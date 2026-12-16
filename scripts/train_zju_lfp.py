"""Paired ZJU flow experiments with LoRA or direct Qwen DiT tail updates."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from diffusers.training_utils import _collate_lora_metadata
from peft import get_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file

from zju_common import digest
from zju_flow import METRICS, FlowInputs, FlowStep, model_with_lora, validate_flow
from zju_lfp import FLOW, make_order, snapshot_steps, validate_views
from zju_protocol import TRAIN, VALIDATION
from zju_tail import PROMPT, WEIGHTS, adamw_parameters, configure_tail, load_tail, perturb_text, save_tail


def snapshot(path, net, params, opt, step, config, metrics, history):
    dest = path / f"step-{step:05}"
    tmp = path / f".step-{step:05}-{os.getpid()}"
    tmp.mkdir()
    tail = config.get("tune") == "tail"
    if tail:
        adapter = tmp / WEIGHTS
        save_tail(params, adapter)
    else:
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
        trainable=None if tail else {k: p.detach().cpu() for k, p in params.items()},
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
    if "lfp_projection.weight" in params:
        receipt["projection_rms"] = params["lfp_projection.weight"].detach().square().mean().sqrt().item()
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
    tail = config.get("tune") == "tail"
    if digest(d / "state.pt") != receipt["state_sha"] or (
        not tail and digest(d / "pytorch_lora_weights.safetensors") != receipt["adapter_sha"]
    ):
        raise ValueError("Checkpoint hash mismatch")
    state = torch.load(d / "state.pt", map_location="cpu", weights_only=True)
    if state["config"] != config or (not tail and state["trainable"].keys() != params.keys()):
        raise ValueError("Changed schedule, cached data, weights or training configuration")
    if tail:
        load_tail(params, d / WEIGHTS, receipt["adapter_sha"])
    else:
        for key, p in params.items():
            p.data.copy_(state["trainable"][key])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    history = [json.loads(line) for line in (d / "train.jsonl").read_text().splitlines()]
    step = state["step"]
    if (
        step != len(history)
        or step != receipt["step"]
        or any(r["step"] != i for i, r in enumerate(history, 1))
    ):
        raise ValueError("Inconsistent step history")
    if len(opt.state) != len(params) or any(int(v["step"]) != step for v in opt.state.values()):
        raise ValueError("Incomplete optimizer state")
    return history


def run(a):
    tail = a.tune == "tail"
    if a.lr is None:
        a.lr = 5e-6 if tail else 1e-4
    if (
        a.steps < 1
        or not math.isfinite(a.lr)
        or a.lr <= 0
        or (a.stop_after is not None and a.stop_after < 1)
    ):
        raise ValueError("Use positive steps and a finite positive learning rate")
    if a.projection_lr is not None and (not tail or a.no_spatial):
        raise ValueError("--projection-lr requires spatial tail training")
    if tail:
        a.eager = True
    if (
        not 0 <= a.text_noise <= 1
        or (not tail and (a.text_noise or a.no_spatial))
        or (tail and a.optimizer != "adamw")
    ):
        raise ValueError("Spatial/noise options require tail training with AdamW")
    root = a.root
    out = root / a.name
    if Path(a.name).name != a.name or a.name in ("", ".", ".."):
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
    n = validate_views(rows, views["views"])
    features = root / "features.safetensors"
    with safe_open(features, framework="pt") as f:
        if f.metadata()["views_sha"] != digest(viewpath) or f.metadata()["model"] != a.model:
            raise ValueError("Cache and source mismatch")
        caption = f.metadata().get("prompt")
        if caption not in (PROMPT, None) or (tail and caption != PROMPT):
            raise ValueError("DiT tail training requires the fixed short prompt cache")
    bank = load_file(str(features))
    if tail:
        positions = bank["text_positions"]
        if not positions.any() or (positions & bank["img_mask"][:, :-64]).any():
            raise ValueError("Invalid user text span")
        positions = positions.cuda()
        text_gen = torch.Generator(device="cuda")
    if tuple(bank["target"].shape) != (n + VALIDATION, 256, 64):
        raise ValueError("Unexpected cache")
    order = make_order(TRAIN, views["views"], a.steps, a.seed)
    schedule = torch.randint(
        1000, (a.steps,), generator=torch.Generator().manual_seed(a.seed + 1)
    ).tolist()
    data = FlowInputs(a.model, bank)

    def train_batch(j):
        batch = data(order[j], schedule[j], 10_000_000 * a.seed + j)
        if tail and a.text_noise:
            batch[2] = perturb_text(
                batch[2],
                positions,
                a.text_noise,
                text_gen.manual_seed(1_000_000_000 + a.seed * 10_000_000 + j),
            )
        return batch

    if tail:
        from diffusers import QwenImage21Transformer2DModel

        net = QwenImage21Transformer2DModel.from_pretrained(
            a.model, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        params = configure_tail(net, not a.no_spatial)
        net.cuda().train()
    else:
        net, params = model_with_lora(a.model)
    trainable = list(params.values())
    hasher = hashlib.sha256()
    for p in trainable:
        hasher.update(p.detach().cpu().contiguous().numpy())
    initial = hasher.hexdigest()
    if a.optimizer == "muon":
        from zju_muon import LoRAMuon

        opt = LoRAMuon(trainable, lr=a.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(
            adamw_parameters(params, a.projection_lr), lr=a.lr, weight_decay=1e-4, fused=True
        )
    flow = FlowStep(net, bank, a.objective)
    config = dict(
        steps=a.steps,
        lr=a.lr,
        seed=a.seed,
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
        validation_indices=FLOW["validation_indices"],
        torch_version=str(torch.__version__),
        eager=a.eager,
    )
    if tail:
        config.update(
            tune="tail",
            blocks=[30, 31],
            spatial=not a.no_spatial,
            prompt=PROMPT,
            text_noise=a.text_noise,
            text_rng="1000000000 + seed*10000000 + zero_based_step",
        )
    else:
        config.update(rank=8, alpha=8)
        if caption is not None:
            config["prompt"] = caption
    if a.projection_lr is not None:
        config["projection_lr"] = a.projection_lr
    if a.optimizer == "muon":
        config["muon"] = {
            k: opt.defaults[k] for k in ("momentum", "nesterov", "ns_steps", "adjust_lr_fn")
        }
    if a.resume:
        history = restore(out, config, params, opt)
    else:
        (out / "config.json").write_text(json.dumps(config, indent=2))
        history = []
    print("ready", a.name, "initial", initial[:12], "resume", len(history), flush=True)
    end = min(a.stop_after or a.steps, a.steps)
    if len(history) >= end:
        return
    if not tail:
        flow.prepare(train_batch(len(history)), trainable, eager=a.eager)
    torch.cuda.empty_cache()

    def validate():
        return validate_flow(flow, data, rows, config["validation_indices"])

    if not history and not a.smoke:
        base = validate()
        (out / "base.json").write_text(json.dumps(base, indent=2))
        print("base", base["mean"], flush=True)
    start = len(history)
    checkpoints = set(snapshot_steps(end, tail))
    begin = time.monotonic()
    for j in range(start, end):
        k = j + 1
        values = flow(train_batch(j))
        if tail and j == start:
            if any(p.grad is None for p in trainable):
                raise RuntimeError("Missing gradient in DiT tail")
            if not a.no_spatial:
                proj_grad = net.lfp_projection.weight.grad.norm().item()
                if not proj_grad > 0:
                    raise RuntimeError("Mask projection has no gradient")
                print("projection gradient", proj_grad, flush=True)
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
        if k in checkpoints:
            metrics = validate() if not a.smoke else dict(mean={})
            snapshot(out, net, params, opt, k, config, metrics, history)
    print("completed", end, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--objective", choices=["global", "lfp"], required=True)
    p.add_argument("--steps", type=int, default=FLOW["steps"])
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--tune", choices=["lora", "tail"], default="lora")
    p.add_argument(
        "--no-spatial", action="store_true", help="Omit the target mask projection in the tail ablation"
    )
    p.add_argument(
        "--text-noise", type=float, default=0.0, help="Fraction of per-user-token RMS, training only"
    )
    p.add_argument(
        "--projection-lr", type=float, help="Optional separate LR for the zero-initialized projection"
    )
    p.add_argument("--lr", type=float, help="Defaults to 5e-6 for tail and 1e-4 for LoRA")
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--smoke", action="store_true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    run(p.parse_args())
