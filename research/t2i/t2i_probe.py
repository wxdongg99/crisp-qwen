"""Replay fixed *training* probes across archived T2I LoRAs. Does not read evaluation data."""

import argparse
import csv
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import mean

import numpy as np

from research.t2i.t2i_alignment import centered, effective_rank, extract
from research.t2i.t2i_spectra import spectrum, Changes, energies
from research.t2i.t2i_validation import evaluating, on_device
from research.t2i.train_t2i_mask import WEIGHTS
from crisp_qwen.core.io import read, require, atomic_json
from crisp_qwen.core.hashing import digest

SIGMAS = [0.875, 0.625, 0.375, 0.125]
STEPS = list(range(0, 1001, 100))
PROJECTIONS = ["to_q", "to_k", "to_v", "to_out.0"]


def valid_grid(t, sigma):
    return sigma == SIGMAS and np.allclose(t, SIGMAS, atol=1e-7, rtol=0)


def split_clean(y, batches):
    """Centering is linear. Retain the original per-noise foreground centering."""
    import torch

    result = []
    for i in range(len(y)):
        x = torch.cat([tokens[i, active].float() for tokens, active, _, _ in batches])
        value = centered(x[None])[0] - batches[0][3][i].float() * y[i]
        result.append(effective_rank(value[None].cpu()))
    return result


def source(root, group):
    """Verify the isolated training feature cache and each archived checkpoint identity."""
    import torch

    proto = read(root / "protocol.json")
    index = proto["labels"].index(group)
    cat = group.split("/")[0]
    transfer = "panels" in proto
    if transfer:
        cache = root / "jobs" / f"{cat}.pt"
        job = read(cache.with_suffix(".json"))
        require(
            not job["steps"]
            and job["input_sha"] == digest(cache)
            and job["manifest"] == proto["panels"][cat]["manifest"],
            "Changed support cache",
        )
        record = read(root / f"frozen/prediction-{index}.json")
        csv_path = root / "frozen/runs" / group / "alignment.csv"
        require(
            record["group"] == group and digest(csv_path) == record["training_trace"],
            "Changed training trace",
        )
    else:
        folder = root / "staging/probes"
        cache = folder / "probing/training-inputs.pt"
        record = read(folder / "features/receipt.json")
        csv_path = folder / f"features/{index}.csv"
        require(
            not record["reference"]
            and record["panel"] == proto["panel"]
            and record["inputs"] == digest(cache)
            and digest(csv_path) == record["files"][str(index)],
            "Changed support probes",
        )
    with csv_path.open() as f:
        trace = list(csv.DictReader(f))
    require(
        [int(x["step"]) for x in trace] == STEPS
        and all(x["group"] == group and "val_loss" not in x for x in trace),
        "Unverified input trace",
    )
    files = {}
    for row in trace[1:]:
        step = row["step"]
        path = root / "weights" / step / group / WEIGHTS
        sha = record["adapters"][step] if transfer else row["weight"]
        require(digest(path) == sha, "Changed LoRA identity")
        files[int(step)] = (path, sha)
    bank = torch.load(cache, weights_only=True, map_location="cpu")
    bank = bank["alignment"] if transfer else bank
    inputs = on_device(bank, [group])[group]
    require(
        all(valid_grid(t.tolist(), s.tolist()) and len(mask) == 256 for _, mask, t, s in inputs[1]),
        "Unexpected noise grid",
    )
    return inputs, files, trace, digest(cache)


def factors(path):
    import torch
    from safetensors import safe_open

    names = [f"transformer_blocks.{i}.attn.{k}" for i in range(32) for k in PROJECTIONS]
    with safe_open(path, framework="pt", device="cpu") as file:
        cfg = json.loads(file.metadata()["lora_adapter_metadata"])
        require(
            cfg["transformer.lora_alpha"] == cfg["transformer.r"] == 4
            and not cfg["transformer.use_rslora"]
            and not cfg["transformer.use_dora"]
            and not cfg["transformer.alpha_pattern"],
            "Expected plain rank-4 updates with unit scaling",
        )
        require(len(file.keys()) == 2 * len(names), "Unexpected LoRA parameters")
        for name in names:
            a, b = [file.get_tensor(f"transformer.{name}.lora_{key}.weight") for key in "AB"]
            require(
                a.shape == b.T.shape == (4, 4096) and a.dtype == b.dtype == torch.bfloat16,
                "Unexpected adapter",
            )
            yield name, a.float(), b.float()


@contextmanager
def install(net, path):
    """Replace only the 256 LoRA factors. Observe the actual image inputs to every projection."""
    measurements = []
    hooks = []
    try:
        for name, a, b in factors(path):
            module = net.get_submodule(name)
            require(
                module.active_adapters == ["probe"]
                and module.scaling["probe"] == 1.0
                and not module.disable_adapters,
                "Inactive update",
            )
            module.lora_A["probe"].weight.copy_(a)
            module.lora_B["probe"].weight.copy_(b)
            item = spectrum(a.numpy(), b.numpy())
            hits = []

            def capture(mod, args, mat=a.cuda(), gram=(b.T @ b).cuda(), seen=hits):
                seen.append(energies(args[0][:, -256:], mat, gram))

            hooks.append(module.register_forward_pre_hook(capture))
            measurements.append((item, hits))
        yield measurements
    finally:
        for h in hooks:
            h.remove()


def alignment(items, n):
    import torch

    require(len(items) == 128 and all(len(hits) == n for _, hits in items), "Missing attention inputs")
    e = torch.stack([torch.stack(v).sum(0) for _, v in items]).double().cpu().numpy()
    w = np.array([item["energy"] for item, _ in items])[:, None]
    ratio = e[:, :, 1] / (e[:, :, 0] * w)
    require(np.isfinite(ratio).all() and ratio.min() > 0 and ratio.max() <= 1.00001, "Bad energy ratio")
    for (row, _), values in zip(items, 1 + np.log(ratio) / (2 * np.log(4096))):
        row["lar"] = values.tolist()
    return [item for item, _ in items]


def observe(net, inputs, changes, step):
    with evaluating(net):
        metrics, rep = extract(net, *inputs)
        y = rep.view(4, metrics["fg_tokens"], -1)
        clean = split_clean(y, inputs[1])
        require(abs(mean(clean) - metrics["clean_rank"]) < 1e-4, "Noise decomposition error")
        return dict(step=step, **metrics, clean=clean, changes=changes.update(y))


def run(args):
    import torch
    from diffusers import QwenImage21Pipeline

    queue = []
    for root in (args.sweep, args.transfer):
        for key in read(root / "protocol.json")["labels"]:
            queue.append((root, key))
    require(len(set(k for _, k in queue)) == len(queue) == 28, "Duplicate or missing group")
    queue = queue[args.index :: args.workers]
    pipe = QwenImage21Pipeline.from_pretrained(
        str(args.model), vae=None, text_encoder=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    net = pipe.transformer.requires_grad_(False).to("cuda", dtype=torch.bfloat16).eval()
    tasks = []
    for root, group in queue:
        out = args.dest / (group.replace("/", "-") + ".json")
        inputs, files, trace, sha = source(root, group)
        if out.exists():
            data = read(out)
            require(
                data["cache"] == sha
                and data["group"] == group
                and [v["weight"] for v in data["rows"][1:]] == [w for _, w in files.values()],
                "Partial probe",
            )
            continue
        changes = Changes()
        rows = [dict(weight="base", layers=[], **observe(net, inputs, changes, 0))]
        tasks.append((group, out, inputs, files, trace, sha, changes, rows))
        print("base", group, len(inputs[1]), flush=True)
    if not tasks:
        return
    pipe.load_lora_weights(str(tasks[0][3][100][0].parent), adapter_name="probe", local_files_only=True)
    pipe.set_adapters("probe")
    net.requires_grad_(False).eval()
    with torch.inference_mode():
        for group, out, inputs, files, trace, sha, changes, rows in tasks:
            for step, (path, weight) in files.items():
                with install(net, path) as items:
                    obs = observe(net, inputs, changes, step)
                rows.append(dict(weight=weight, layers=alignment(items, len(inputs[1])), **obs))
                print("stage", group, step, flush=True)
            errors = {}
            for k in ("clean_rank", "rank", "correlation", "lar", "fg_lar"):
                errors[k] = max(
                    abs(float(ref[k]) - (r[k] if k != "correlation" else r["changes"]["pooled"]))
                    for r, ref in zip(rows, trace)
                    if ref[k]
                )
            require(
                all(r["fg_tokens"] == int(float(ref["fg_tokens"])) for r, ref in zip(rows, trace)),
                "Different mask selection",
            )
            atomic_json(
                out,
                dict(
                    group=group,
                    cache=sha,
                    device=torch.cuda.get_device_name(),
                    sigma=SIGMAS,
                    images=len(inputs[1]),
                    errors=errors,
                    rows=rows,
                ),
            )
            print("saved", group, errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("sweep", "transfer", "model", "dest"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    require(0 <= args.index < args.workers <= 28, "Invalid shard")
    run(args)
