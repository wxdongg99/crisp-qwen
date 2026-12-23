"""Warmed wall-clock cost of reversible probes vs batch-four training, no persisted updates."""

from pathlib import Path
import argparse
import time
import numpy as np

from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gradient_probe import (
    Trial,
    parameters,
    measure_step,
    WEIGHTS,
    activate,
    copy_adapter,
)
from research.t2i.t2i_validation import velocity_error


def timed(fn, n):
    import torch

    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        tic = time.monotonic()
        fn()
        torch.cuda.synchronize()
        times.append(time.monotonic() - tic)
    return times


class CosineProbe(Trial):
    """The low-cost policy has no need for hypothetical parameter updates."""

    def measure(self):
        import torch

        grads = torch.autograd.grad(self.loss(self.batch), self.params)
        return (torch.cat([g.flatten() for g in grads]),)


def benchmark(root, model):
    import torch
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import load_file

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tasks = read(root / "bank/tasks.json")
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    activate(pipe, root / "weights/0/500" / WEIGHTS)
    params = parameters(net)
    data = []
    for i in (0, 1, 3):
        task = tasks[i]
        path = root / f"weights/{i}/500" / WEIGHTS
        require(
            digest(path) == task["weights"]["500"]
            and digest(root / "bank" / task["bank"]) == task["sha"],
            "Changed benchmark inputs",
        )
        bank = load_file(str(root / "bank" / task["bank"]), device="cuda")
        x, y, t = bank["tokens"], bank["target"], bank["times"]
        src = torch.arange(4, device="cuda")
        z = (x[src % len(x), src], y[src % len(x), src], t, None)
        weights = load_file(str(path), device="cuda")
        with torch.no_grad():
            copy_adapter(net, weights)
        net.train()
        optimizer = torch.optim.AdamW(params, lr=1e-4)

        def update():
            optimizer.zero_grad(set_to_none=True)
            velocity_error(net, bank["prompt"], z).mean().backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        timed(update, 5)
        base = timed(update, 20)
        optimizer.zero_grad(set_to_none=True)
        optimizer = None
        with torch.no_grad():
            copy_adapter(net, weights)
        net.eval()
        args = (net, params, bank["prompt"], x[0, :1], y[0, :1], t[:1])
        full = Trial(*args)

        def check():
            return measure_step(full, bank, False)

        normal = timed(check, 3)
        full = None
        cheap = CosineProbe(*args)

        def small():
            grad = torch.stack(
                [
                    torch.stack([cheap.run(x, y, t, m, j, 0.0)[0].clone() for m in range(3)])
                    for j in (0, 1)
                ]
            )
            norm = torch.nn.functional.normalize(grad, dim=-1)
            return ((norm @ norm.mT).sum() - 6).item() / 12

        small()
        fast = timed(small, 5)
        cheap = None
        result = dict(
            group=task["group"],
            n=len(x),
            base=base,
            normal=normal,
            fast=fast,
            pct100=np.median(normal) / np.median(base),
            pct10=10 * np.median(normal) / np.median(base),
            pct200=0.5 * np.median(fast) / np.median(base),
        )
        print(task["group"], result["pct100"], result["pct10"], result["pct200"], flush=True)
        data.append(result)
    atomic_json(root / "cost.json", dict(device=torch.cuda.get_device_name(), results=data))


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args.root, args.model)
