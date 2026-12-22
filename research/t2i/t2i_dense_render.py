"""Fixed-draw dense rendering and counterfactual module swaps between archived LoRA endpoints."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import time
from research.t2i.t2i_dense_train import FOCUS
from research.t2i.t2i_dense_probe import BANDS, load_support, stage, activate
from research.t2i.train_t2i_mask import WEIGHTS
from research.t2i.t2i_mask_render import generate
from crisp_qwen.core.io import locked, read, require, staged_dir, atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.vae import resolve_vae, pipeline

SWAPS = ("600", "700", "all_v", "not_v", *BANDS, *(k + "_v" for k in BANDS))


def patch_keys(keys, arm, bands):
    require(arm in SWAPS and len(keys) == 256, "Unexpected swap")
    out = set()
    for k in keys:
        tokens = k.split(".")
        layer = int(tokens[2])
        is_v = tokens[4] == "to_v"
        require(
            tokens[:2] == ["transformer", "transformer_blocks"] and tokens[-2] in ("lora_A", "lora_B"),
            "Unknown tensor name",
        )
        band = next(n for n, (i, j) in zip(BANDS, bands) if i <= layer <= j)
        if (
            arm in ("700", band)
            or (arm in (band + "_v", "all_v") and is_v)
            or (arm == "not_v" and not is_v)
        ):
            out.add(k)
    require(
        all(k.replace("lora_A", "lora_B") in out and k.replace("lora_B", "lora_A") in out for k in out),
        "Split LoRA pair",
    )
    return out


def copy_adapter(net, tensors):
    import torch

    for k, v in tensors.items():
        path, side = k[len("transformer.") :].rsplit(".lora_", 1)
        layer = net.get_submodule(path)
        require(
            layer.scaling["probe"] == 1.0
            and layer.active_adapters == ["probe"]
            and not layer.disable_adapters,
            "Inactive adapter",
        )
        factor = layer.lora_A if side == "A.weight" else layer.lora_B
        require(side in ("A.weight", "B.weight") and v.dtype == torch.bfloat16, "Unknown adapter")
        factor["probe"].weight.copy_(v)


def anchor_pair(work, i, case):
    from safetensors.torch import load_file

    pair = []
    for s in ("600", "700"):
        f = work / "anchors" / str(i) / s / WEIGHTS
        require(digest(f) == case["sha"][s], "Different original endpoint")
        pair.append(load_file(str(f)))
    require(pair[0].keys() == pair[1].keys(), "Unpaired endpoints")
    return pair


def select_steps(tag, steps=None):
    todo = (
        list(SWAPS)
        if tag in ("swap", "swap_main")
        else [str(i) for i in (range(610, 701, 10) if tag == "branch" else FOCUS)]
    )
    if tag == "branch":
        todo = ["600", *todo, "old700"]
    if steps is None:
        return todo
    require(
        steps and len(set(steps)) == len(steps) and all(str(s) in todo for s in steps),
        "Invalid stage list",
    )
    return [str(s) for s in steps]


def run(a):
    from diffusers import QwenImage21Pipeline
    from safetensors.torch import load_file
    import torch

    plan = read(a.work / "plan.json")
    case = plan["cases"][a.index]
    g = case["group"]
    tag = a.mode
    source = a.work / ("branch" if tag == "branch" else ".")
    seed, count = (
        (plan["seeds"][0], plan["n"][0])
        if tag in ("main", "swap_main")
        else (plan["seeds"][1], plan["n"][1])
    )
    params = SimpleNamespace(
        lora_root=None,
        count=count,
        seed=seed,
        batch=16,
        cfg=plan["cfg"],
        steps=plan["sampler_steps"],
        size=256,
    )
    todo = select_steps(tag, a.steps)
    out = a.work / "render" / tag / g
    todo = [key for key in todo if not (out / key / "result.json").is_file()]
    if not todo:
        return
    emb = load_support(a.work, a.index, case)[0]
    if tag in ("swap", "swap_main", "branch"):
        old, new = anchor_pair(a.work, a.index, case)
        template = a.work / "anchors" / str(a.index) / "600" / WEIGHTS
    else:
        template = stage(source, g, int(todo[0]))[0]
    vae = resolve_vae(a.model)
    with torch.inference_mode():
        pipe = pipeline(QwenImage21Pipeline, str(a.model), vae, torch.bfloat16, text_encoder=None)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_slicing()
        pipe.vae.cuda().eval()
        net = pipe.transformer.cuda().eval()
        activate(pipe, template)
        for key in todo:
            with locked(out / f".{key}.lock", wait=True):
                if (out / key / "result.json").is_file():
                    continue
                if tag == "branch" and key in ("600", "old700"):
                    state = old if key == "600" else new
                    meta = dict(sha=case["sha"]["600" if key == "600" else "700"])
                elif tag in ("swap", "swap_main"):
                    change = patch_keys(old, key, plan["block_bands"])
                    state = {k: new[k] if k in change else old[k] for k in old}
                    meta = dict(
                        anchors=[case["sha"][s] for s in ("600", "700")], swapped=len(change) // 2
                    )
                else:
                    path, who = stage(source, g, int(key))
                    state = load_file(str(path))
                    meta = dict(sha=who["sha"])
                require(len(state) == 256, "Incomplete adapter")
                copy_adapter(net, state)
                start = time.monotonic()
                with staged_dir(out / key) as tmp:
                    rows = generate(pipe, {g: emb}, None, tmp, params, [g])
                    atomic_json(
                        tmp / "result.json",
                        dict(
                            group=g,
                            mode=tag,
                            key=key,
                            device=torch.cuda.get_device_name(),
                            host=a.host,
                            vae=vae.identity,
                            model=meta,
                            rows=rows,
                            plan=digest(a.work / "plan.json"),
                            **vars(params),
                        ),
                    )
                print("done", tag, g, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--mode", choices=("main", "swap", "swap_main", "check", "branch"), required=True)
    p.add_argument("--steps", type=int, nargs="+")
    run(p.parse_args())
