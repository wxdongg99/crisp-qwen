"""Same-image, same-noise CFG sweep for Qwen-Image-2.1, using zju_maskbank.py inputs."""

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time

import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from run_zju import guidance_kwargs
from zju_maskbank import digest
from zju_pairs import fingerprint


class BatchEdit(QwenImage21Pipeline):
    """Use one guide per sample and retain the positive and negative slot layouts separately."""

    def encode_prompt(self, *args, **kwargs):
        embeds = kwargs.get("prompt_embeds")
        if embeds is not None:
            kwargs["image_pad_mask"] = self.layouts[id(embeds)]
        return super().encode_prompt(*args, **kwargs)

    def prepare_latents(self, images, batch_size, *args, **kwargs):
        # The public img2img call otherwise repeats guide zero for every prompt.
        if len(images) != 1 or batch_size != len(self.guides) or self.guides[0].size != (256, 256):
            raise ValueError("Expected one 256px condition per sample")
        tensors = [images[0]] + [
            self.image_processor.preprocess(x, width=256, height=256).unsqueeze(2) for x in self.guides[1:]
        ]
        return super().prepare_latents([torch.cat(tensors)], batch_size, *args, **kwargs)


def guide(data, row):
    x = Image.open(data / "pairs" / row["key"] / "guide.png").convert("RGBA")
    if x.size != (256, 256) or fingerprint(x) != row["guide_sha"]:
        raise ValueError(f"Changed condition {row['key']}")
    return x


def stack(pipe, states):
    if any(a is not None or not torch.equal(mask, states[0][2]) for _, a, mask in states):
        raise ValueError("Cannot share these image token layouts")
    e = torch.cat([x[0] for x in states]).cuda()
    pipe.layouts[id(e)] = torch.cat([x[2] for x in states]).cuda()
    return e


def batches(rows, n):
    for start in range(0, len(rows), n):
        yield rows[start : start + n]


def path_for(dest, cfg, key):
    return dest / f"cfg-{cfg:g}" / (key + ".png")


@torch.no_grad()
def run(a):
    if not a.scales or len(set(a.scales)) != len(a.scales) or a.batch < 1 or a.steps < 1:
        raise ValueError("Expected unique CFG values and a positive batch size and steps")
    for s in a.scales:
        guidance_kwargs(s, a.negative)
    spec = a.data / ("manifest.json" if a.full else "preview.json")
    all_rows = json.loads(spec.read_text())
    policies = {r.get("base_mode", "matched") for r in all_rows}
    if len(policies) != 1 or not policies.issubset({"mixed", "matched"}):
        raise ValueError("Mixed or unknown base policies in input manifest")
    print("Normal pool in prepared inputs:", policies.pop(), flush=True)
    if not (0 <= a.shard < a.shards):
        raise ValueError("Invalid shard")
    rows = all_rows[a.shard :: a.shards]
    if a.limit:
        rows = rows[: a.limit]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Unexpected sample IDs")
    weight = a.adapter / "pytorch_lora_weights.safetensors"
    info = dict(
        model=a.model,
        adapter=str(a.adapter),
        weight_sha=digest(weight),
        input_sha=digest(spec),
        scales=a.scales,
        negative=a.negative,
        steps=a.steps,
        batch=a.batch,
        shard=a.shard,
        shards=a.shards,
        keys=[r["key"] for r in rows],
    )
    train_config = a.adapter.parent / "config.json"
    caption = json.loads(train_config.read_text()).get("prompt") if train_config.is_file() else None
    if caption:
        info["prompt"] = caption
    receipt = a.dest / "launch.json"
    ledger = a.dest / "records.jsonl"
    done = set()
    if a.dest.exists():
        if not a.resume or not receipt.is_file() or json.loads(receipt.read_text()) != info:
            raise ValueError("Use a new output directory or resume the exact same settings")
        if ledger.exists():
            for record in map(json.loads, ledger.read_text().splitlines()):
                k = record["key"]
                scale = record["scale"]
                slot = (k, scale)
                if (
                    slot in done
                    or k not in info["keys"]
                    or scale not in a.scales
                    or digest(path_for(a.dest, scale, k)) != record["sha256"]
                ):
                    raise ValueError(f"Invalid prior output {slot}")
                done.add(slot)
    else:
        a.dest.mkdir(parents=True)
        receipt.write_text(json.dumps(info, indent=2))
    todo = [
        part
        for part in batches(rows, a.batch)
        if any((r["key"], s) not in done for r in part for s in a.scales)
    ]
    if not todo:
        print("Already completed")
        return
    pipe = BatchEdit.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.cuda().eval()
    cache = {}
    for r in (r for cells in todo for r in cells):
        x = guide(a.data, r)
        prompts = [caption or r["caption"]] + ([a.negative] if max(a.scales) > 1 else [])
        for branch, text in enumerate(prompts):
            e, mask, pad = pipe.encode_prompt(prompt=text, image=[x], device="cuda:0")
            if mask is not None or int(pad.sum()) != 64:
                raise ValueError("Unexpected guide layout")
            cache[r["key"], branch] = (e.cpu(), None, pad.cpu())
    print("encoded", len(cache), "condition and prompt pairs", flush=True)
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    pipe.transformer.cuda().eval()
    pipe.vae.cuda().eval()
    pipe.load_lora_weights(str(a.adapter))
    pipe.transformer.eval()
    assert len(pipe.get_active_adapters()) == 1
    print("adapter", pipe.get_active_adapters(), info["weight_sha"][:12], flush=True)
    counts = Counter()

    def count_calls(module, inputs, kwargs):
        counts[id(kwargs["kv_cache"])] += 1

    handle = pipe.transformer.register_forward_pre_hook(count_calls, with_kwargs=True)
    for chunk in todo:
        pipe.layouts = {}
        pipe.guides = [guide(a.data, r) for r in chunk]
        prompt = stack(pipe, [cache[r["key"], 0] for r in chunk])
        negative = stack(pipe, [cache[r["key"], 1] for r in chunk]) if max(a.scales) > 1 else None
        for scale in a.scales:
            if all((r["key"], scale) in done for r in chunk):
                continue
            counts.clear()
            start = time.monotonic()
            result = pipe(
                image=pipe.guides[0],
                prompt_embeds=prompt,
                negative_prompt_embeds=negative if scale > 1 else None,
                true_cfg_scale=scale,
                generator=[torch.Generator("cuda").manual_seed(r["seed"]) for r in chunk],
                width=256,
                height=256,
                output_resolution=256,
                num_inference_steps=a.steps,
                use_kv_cache=True,
            ).images
            expected = [a.steps] * (2 if scale > 1 else 1)
            if (
                len(result) != len(chunk)
                or list(counts.values()) != expected
                or pipe.num_timesteps != a.steps
            ):
                raise ValueError(f"Unexpected forward counts {counts} for scale {scale}")
            for r, out in zip(chunk, result):
                key = r["key"]
                if (key, scale) in done:
                    continue
                path = path_for(a.dest, scale, key)
                path.parent.mkdir(exist_ok=True)
                if path.exists() or out.size != (256, 256):
                    raise ValueError(path)
                out.save(path)
                row = dict(
                    key=key,
                    scale=scale,
                    seed=r["seed"],
                    guide_sha=r["guide_sha"],
                    sha256=digest(path),
                    mask_sha=r["mask_sha"],
                    calls=list(counts.values()),
                )
                with ledger.open("a") as f:
                    print(json.dumps(row), file=f)
                done.add((key, scale))
            print(
                "rendered",
                len(done),
                "/",
                len(rows) * len(a.scales),
                chunk[0]["key"],
                scale,
                "forward",
                list(counts.values()),
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
        del prompt, negative
    handle.remove()
    assert len(done) == len(rows) * len(a.scales)
    print("completed", len(done), "peak MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    for opt in ("data", "dest", "adapter"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    p.add_argument("--negative", default="")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--full", action="store_true")
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
