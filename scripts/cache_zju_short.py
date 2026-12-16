"""Replace only the image-conditioned prompt in a verified ZJU LFP cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from qwen_compat import prompt_ids
from zju_common import digest, save_features
from zju_lfp import validate_views
from zju_pairs import mark
from zju_protocol import GUIDE_SLOTS
from zju_tail import PROMPT
from zju_vae import add_vae, default_model, resolve_vae


def text_positions(pipe, guide, caption, pad):
    """Select the literal user text, excluding image slots, delimiters and assistant/system tokens."""
    tokenizer = pipe.processor.tokenizer
    template = pipe.prompt_template_ti2i.format(caption)
    tokens = pipe.processor(text=[template], images=[guide.convert("RGB")], return_tensors="pt")
    ids, image_token = prompt_ids(pipe, tokens)
    if not torch.equal(ids == image_token, pad[0]):
        raise ValueError("Encoder layout changed")
    words = tokenizer.encode(caption, add_special_tokens=False)
    hits = [i for i in range(len(ids)) if ids[i : i + len(words)].tolist() == words]
    if not words or len(hits) != 1:
        raise ValueError("Cannot identify an unambiguous user prompt span")
    selected = torch.zeros_like(pad, dtype=torch.bool)
    selected[:, hits[0] : hits[0] + len(words)] = True
    if (selected & pad).any():
        raise ValueError("Text overlaps image slots")
    return selected


@torch.no_grad()
def build(a):
    from diffusers import QwenImage21Pipeline

    views = a.source / "inputs/views.json"
    arrays = views.with_suffix(".npz")
    vae = resolve_vae(a.model, a.vae)
    old = a.source / "features.safetensors"
    cfg = json.loads(views.read_text())
    validate_views(cfg["rows"], cfg["views"])
    if a.output.exists():
        raise FileExistsError(a.output)
    if digest(arrays) != cfg["arrays_sha256"]:
        raise ValueError("Changed training images")
    with safe_open(old, framework="pt") as f:
        if f.metadata()["views_sha"] != digest(views) or f.metadata()["model"] != a.model:
            raise ValueError("Source cache mismatch")
        vae.check_cache(f.metadata())
        bank = {k: f.get_tensor(k) for k in ("target", "condition", "mask")}
    with np.load(arrays) as data:
        x, masks = data["target"], data["mask"]
        if not torch.equal(bank["mask"], torch.from_numpy(data["coverage"])):
            raise ValueError("LFP mismatch")
    if len(x) != len(cfg["rows"]) or len(x) != len(bank["target"]):
        raise ValueError("Wrong number of views")
    pipe = QwenImage21Pipeline.from_pretrained(
        a.model, transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.text_encoder.requires_grad_(False).eval().cuda()
    embeddings = []
    for i, (im, mask) in enumerate(zip(x, masks, strict=True)):
        guide = mark(Image.fromarray(im), mask).convert("RGBA")
        e, attn, slots = pipe.encode_prompt(prompt=PROMPT, image=[guide], device="cuda:0")
        if i == 0:
            pad = slots.cpu()
            bank["text_positions"] = text_positions(pipe, guide, PROMPT, pad)
            bank["img_mask"] = torch.cat([pad, pad.new_ones((1, GUIDE_SLOTS))], 1)
        if attn is not None or int(slots.sum()) != GUIDE_SLOTS or not torch.equal(pad, slots.cpu()):
            raise ValueError("Incompatible prompt slots")
        embeddings.append(e.cpu())
        if i % 100 == 0:
            print("encoded", i + 1, "/", len(x), flush=True)
    bank["prompt"] = torch.cat(embeddings)
    train = [r["split"] == "train" for r in cfg["rows"]]
    tokens = bank["prompt"][train][:, bank["text_positions"][0]].float()
    rms = tokens.square().mean(-1).sqrt()
    meta = dict(
        views_sha=digest(views),
        model=a.model,
        prompt=PROMPT,
        source_sha=digest(old),
        vae=json.dumps(vae.identity, sort_keys=True),
    )
    save_features(a.output, bank, meta)
    print(
        "cache",
        digest(a.output),
        "text indices",
        bank["text_positions"].nonzero()[:, 1].tolist(),
        "train RMS min/median/max",
        rms.min().item(),
        rms.median().item(),
        rms.max().item(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default=default_model())
    build(p.parse_args())
