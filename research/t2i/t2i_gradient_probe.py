"""One-sample LoRA gradients and reversible cross-template SGD probes, without holdout access."""

import argparse
import time
from pathlib import Path

import numpy as np

from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_dense_probe import activate
from research.t2i.t2i_dense_render import copy_adapter
from research.t2i.t2i_probe import PROJECTIONS
from research.t2i.t2i_validation import velocity_error
from research.t2i.train_t2i_mask import WEIGHTS

DELTA = 0.05
TIMES = (875, 625, 375, 125)


def parameters(net):
    import torch

    blocks = []
    for layer in net.transformer_blocks:
        for path in PROJECTIONS:
            module = layer.attn.get_submodule(path)
            for side in (module.lora_A, module.lora_B):
                weight = side["probe"].float().weight
                weight.requires_grad_(True)
                blocks.append(weight)
    require(
        len(blocks) == 256 and all(x.numel() == 16384 and x.dtype == torch.float32 for x in blocks),
        "Unexpected LoRA layout",
    )
    require(sum(p.requires_grad for p in net.parameters()) == 256, "Unexpected trainable weights")
    return blocks


def layout(net, prompt):
    from types import SimpleNamespace
    import torch
    from crisp_qwen.generation.qwen.compat import prefix_segments

    n = prompt.shape[1]
    mask = torch.arange(n + 64, device="cuda") >= n
    expand = torch.arange(n + 64, device="cuda").repeat_interleave(torch.where(mask, 4, 1))
    active = mask[expand]
    shapes = [(1, 16, 16)]
    rotary = net.pos_embed(shapes, active, device=active.device)
    ids, target = net.build_token_metadata(active, shapes)
    require(torch.equal(active, target) and net.config.causal_condition, "Wrong T2I layout")
    return SimpleNamespace(
        model=net,
        expand=expand,
        positions=active.nonzero(as_tuple=True)[0],
        rotary=rotary,
        is_target=target,
        segments=prefix_segments(ids, n),
    )


class Trial:
    """One CUDA graph per prompt length. Replays read current weights and leave them bit-identical."""

    def __init__(self, net, params, prompt, x, y, t, graph=True):
        import torch

        self.net, self.params = net, params
        self.prompt = prompt.clone()
        self.batch = tuple(a.clone() for a in (x, y, t))
        self.other = tuple(a.clone() for a in (x, y, t))
        self.scale = torch.tensor(DELTA, device=x.device)
        self.graph = None
        self.static = None
        if graph:
            eager = self.measure()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.static = layout(net, prompt)
            for _ in range(3):
                self.measure()
            stream = torch.cuda.current_stream()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.values = self.measure()
            self.graph.replay()
            for a, b in zip(eager, self.values):
                require(torch.equal(a, b), "Graph and eager gradients or losses differ")
            print("exact graph replay", prompt.shape[1], flush=True)

    def loss(self, args):
        if self.static is None:
            return velocity_error(self.net, self.prompt, (*args, None)).mean().float()
        from crisp_qwen.generation.qwen.flow import FlowStep
        import torch

        x, y, t = args
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            v = FlowStep.static_forward(self.static, x, self.prompt, t)
        v = v[:, -x.shape[1] :].transpose(1, 2).reshape_as(y)
        return (v.float() - y.float()).square().mean((1, 2)).double().mean().float()

    def measure(self):
        import torch

        loss = self.loss(self.batch)
        grads = torch.autograd.grad(loss, self.params)
        with torch.no_grad():
            flat = torch.cat([g.reshape(-1) for g in grads])
            before = [p.clone() for p in self.params]
            lr = self.scale / flat.norm().clamp_min(1e-12)
            for p, g in zip(self.params, grads):
                p.sub_(g * lr)
            transferred = self.loss(self.other)
            self_loss = self.loss(self.batch)
            for p, q in zip(self.params, before):
                p.copy_(q)
        return flat, torch.stack((loss.detach(), transferred, self_loss, lr))

    def run(self, x, y, t, i, level, scale):
        arrays = x, y, t
        self.scale.fill_(scale)
        for k, bank in enumerate((self.batch, self.other)):
            j = (i + k) % len(x)
            bank[0].copy_(arrays[0][j, level : level + 1])
            bank[1].copy_(arrays[1][j, level : level + 1])
            bank[2].copy_(arrays[2][level : level + 1])
        if self.graph is None:
            return self.measure()
        self.graph.replay()
        return self.values


def measure_step(trial, bank, repeat):
    import torch

    x, y, t = bank["tokens"], bank["target"], bank["times"]
    n = len(x)
    trial.prompt.copy_(bank["prompt"])
    before = torch.cat([p.detach().flatten() for p in trial.params])
    mat = torch.empty((4, 32, 4, n, n), device=x.device)
    records = torch.empty((4, n, 4), device=x.device)
    half = torch.empty_like(records) if repeat else None
    # At most one time band's gradients in memory. Save only unnormalized Gram matrices.
    grads = torch.empty((n, 32, 4, 32768), device=x.device)
    for j in range(4):
        for i in range(n):
            g, v = trial.run(x, y, t, i, j, DELTA)
            grads[i].copy_(g.view(32, 4, -1))
            records[j, i].copy_(v)
            if repeat:
                _, small = trial.run(x, y, t, i, j, DELTA / 2)
                half[j, i].copy_(small)
        a = grads.permute(1, 2, 0, 3)
        mat[j] = a @ a.transpose(-1, -2)
    after = torch.cat([p.detach().flatten() for p in trial.params])
    require(torch.equal(before, after), "Mutated adapters")
    result = dict(gram=mat.cpu().numpy(), trial=records.cpu().numpy())
    if repeat:
        result["half"] = half.cpu().numpy()
    require(all(np.isfinite(v).all() for v in result.values()), "Nonfinite gradient")
    total = result["gram"].astype(float).sum((1, 2))
    np.testing.assert_allclose(
        np.sqrt(total.diagonal(axis1=1, axis2=2)) * result["trial"][:, :, 3], DELTA, rtol=0.001
    )
    return result


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import load_file

    root = args.root
    tasks = read(root / "bank/tasks.json")
    todo = [tuple(map(int, line.split())) for line in args.queue.read_text().splitlines()]
    require(len(todo) == len(set(todo)) > 0, "Invalid queue")
    code = digest(Path(__file__))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    activate(pipe, root / "weights" / str(todo[0][0]) / str(todo[0][1]) / WEIGHTS)
    params = parameters(net)
    current = None
    trial = None
    for i, s in todo:
        job = tasks[i]
        dest = root / "raw" / str(i) / str(s)
        path = root / "weights" / str(i) / str(s) / WEIGHTS
        sha = job["weights"][str(s)]
        require(job["index"] == i and digest(path) == sha, "Wrong checkpoint")
        info = dict(job=i, step=s, weight=sha, bank=job["sha"], code=code, times=list(TIMES), delta=DELTA)
        if (dest / "done.json").exists():
            old = read(dest / "done.json")
            require(old["spec"] == info and old["sha"] == digest(dest / "data.npz"), "Stale receipt")
            continue
        if i != current:
            f = root / "bank" / job["bank"]
            require(digest(f) == job["sha"], "Training probes changed")
            bank = load_file(str(f), device="cuda")
            np.testing.assert_allclose(bank["times"].cpu().numpy(), np.array(TIMES) / 1000)
            require(len(bank["tokens"]) == len(job["ids"]) >= 3, "Wrong template count")
            current = i
        with torch.no_grad():
            copy_adapter(net, load_file(str(path), device="cuda"))
        if trial is None or trial.prompt.shape != bank["prompt"].shape:
            trial = None
            torch.cuda.empty_cache()
            trial = Trial(
                net,
                params,
                bank["prompt"],
                bank["tokens"][0, :1],
                bank["target"][0, :1],
                bank["times"][:1],
                not args.eager,
            )
        torch.cuda.synchronize()
        tic = time.monotonic()
        result = measure_step(trial, bank, s in (200, 500, 800))
        elapsed = time.monotonic() - tic
        with staged_dir(dest) as tmp:
            np.savez_compressed(tmp / "data.npz", **result)
            atomic_json(
                tmp / "done.json",
                dict(
                    spec=info,
                    sha=digest(tmp / "data.npz"),
                    device=torch.cuda.get_device_name(),
                    seconds=elapsed,
                    peak=torch.cuda.max_memory_allocated() / 2**20,
                    graph=not args.eager,
                ),
            )
        print(
            time.strftime("%T"),
            i,
            s,
            len(job["ids"]),
            round(elapsed, 3),
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "queue", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--eager", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
