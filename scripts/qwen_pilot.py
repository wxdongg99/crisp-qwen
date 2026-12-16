"""Paired raw Qwen edits. Cache image-dependent VLM states before loading DiT on GPU."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from zju_protocol import PILOT_RENDER_STEPS, RENDER_SEEDS


class CachedEdit(QwenImage21Pipeline):
    """Carry the image token mask alongside the prompt as in upstream validation."""

    cached_image_pad_mask = None

    def encode_prompt(self, *args, **kwargs):
        if kwargs.get("prompt_embeds") is not None:
            kwargs["image_pad_mask"] = self.cached_image_pad_mask
        return super().encode_prompt(*args, **kwargs)


def condition(data, row):
    name = "guide.png" if row["split"] == "val" else "base_guide.png"
    return Image.open(data / "pairs" / row["key"] / name).convert("RGBA")


def modes_for(tokens, only_lora):
    if tokens and only_lora:
        raise ValueError("--only-lora requires --adapter")
    if tokens:
        return ("tokens",)
    return ("lora",) if only_lora else ("qwen", "lora")


def check_launch(args):
    """Keep resumed images tied to the same condition set and adapter."""
    if args.steps <= 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Expected positive steps and distinct seeds")
    weights = args.tokens or args.adapter / "pytorch_lora_weights.safetensors"
    identity = dict(
        model=str(args.model),
        method="tokens" if args.tokens else "lora",
        sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
        steps=args.steps,
        seeds=args.seeds,
    )
    if args.only_lora:
        identity["only_lora"] = True
    launch = args.dest / "launch.json"
    if args.dest.exists():
        if not args.resume:
            raise FileExistsError(args.dest)
        if not launch.is_file() or json.loads(launch.read_text()) != identity:
            raise ValueError("Missing or incompatible launch record. Use a new destination.")
    else:
        args.dest.mkdir(parents=True)
        launch.write_text(json.dumps(identity, indent=2) + "\n")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--adapter", type=Path)
    source.add_argument("--tokens", type=Path)
    p.add_argument("--steps", type=int, default=PILOT_RENDER_STEPS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(RENDER_SEEDS))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--only-lora", action="store_true", help="Generate only the adapted arm")
    a = p.parse_args()
    modes = modes_for(a.tokens, a.only_lora)
    check_launch(a)
    done = {}
    ledger = a.dest / "records.jsonl"
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            record = json.loads(line)
            slot = (record["mode"], record["seed"], record["key"])
            f = a.dest / slot[0] / str(slot[1]) / (slot[2] + ".png")
            if slot in done or hashlib.sha256(f.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Invalid existing output {slot}")
            done[slot] = record
        print("Verified previous outputs", len(done), flush=True)
    rows = json.loads((a.data / "manifest.json").read_text())
    rows = [row for split in ("val", "holdout", "support") for row in rows if row["split"] == split]
    valid = {(mode, s, row["key"]) for row in rows for s in a.seeds for mode in modes}
    if not rows or not set(done).issubset(valid):
        raise ValueError("Unexpected generation keys")
    device = "cuda:0"
    pipe = CachedEdit.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.to(device).eval()
    token_bank = None
    if a.tokens:
        from zju_tokens import FabricTokens

        token_bank = FabricTokens(pipe, a.tokens)
    cached = {}
    for row in rows:
        if token_bank:
            token_bank.label = row["label"]
        x = condition(a.data, row)
        prompt, attn, pad = pipe.encode_prompt(prompt=row["caption"], image=[x], device=device)
        assert int(pad.sum()) == 64 and x.size == (256, 256)
        cached[row["key"]] = (prompt, attn, pad)
    print("VLM cache", len(cached), flush=True)
    if token_bank:
        token_bank.handle.remove()
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    gc.collect()
    torch.cuda.empty_cache()
    pipe.transformer.to(device).eval()
    pipe.vae.to(device).eval()
    print("Execution", pipe._execution_device, flush=True)
    assert pipe._execution_device.type == "cuda"
    for mode in modes:
        if mode == "lora":
            pipe.load_lora_weights(str(a.adapter))
            pipe.transformer.eval()
            print("adapter", pipe.get_active_adapters(), flush=True)
            assert len(pipe.get_active_adapters()) == 1
        for i, r in enumerate(rows):
            x = condition(a.data, r)
            e, m, pad = cached[r["key"]]
            pipe.cached_image_pad_mask = pad
            seeds = [s * 1000 + i for s in a.seeds]
            existing = [done.get((mode, s, r["key"])) for s in a.seeds]
            if any(existing):
                for actual, record in zip(seeds, existing):
                    if (
                        not record
                        or record["steps"] != a.steps
                        or record["actual_seed"] != actual
                        or record["prompt"] != r["caption"]
                        or record["condition_sha"] != hashlib.sha256(x.tobytes()).hexdigest()
                    ):
                        raise ValueError(f"Incompatible or partial existing pair {r['key']}")
                continue
            t = time.monotonic()
            result = pipe(
                image=x,
                prompt_embeds=e,
                prompt_embeds_mask=m,
                output_resolution=256,
                height=256,
                width=256,
                true_cfg_scale=1.0,
                num_inference_steps=a.steps,
                num_images_per_prompt=len(seeds),
                generator=[torch.Generator(device).manual_seed(s) for s in seeds],
            ).images
            assert len(result) == len(seeds) and pipe.num_timesteps == a.steps
            for seed, actual, out in zip(a.seeds, seeds, result):
                assert out.size == (256, 256)
                directory = a.dest / mode / str(seed)
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / (r["key"] + ".png")
                if path.exists():
                    raise FileExistsError(path)
                out.save(path)
                with (a.dest / "records.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                mode=mode,
                                key=r["key"],
                                split=r["split"],
                                seed=seed,
                                actual_seed=actual,
                                steps=a.steps,
                                slots=int(pad.sum()),
                                prompt=r["caption"],
                                condition_sha=hashlib.sha256(x.tobytes()).hexdigest(),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            )
                        ),
                        file=f,
                    )
            print(mode, i + 1, r["key"], round(time.monotonic() - t, 2), flush=True)
    print("peak_MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
