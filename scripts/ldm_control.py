"""Matched CRISP Normal control. Run with the LDM environment and import path."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import default_collate

from zju_common import require


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = p.parse_args()
    from ldm.data.personalized import imagenet_templates_small
    from ldm.psp import psp_options, saved_width
    from ldm.util import instantiate_from_config
    from omegaconf import OmegaConf

    rows = json.loads((args.data / "manifest.json").read_text())
    args.dest.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(args.config)
    cfg.model.params.ckpt_path = None
    cfg.model.params.unet_config.params.use_sdpa = False
    torch.manual_seed(23)
    net = instantiate_from_config(cfg.model)
    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    net.prepare_spatial_encoder(optimze_together=True, **psp_options(saved_width(ckpt["state_dict"])))
    net.embedding_manager.prepare_bg_token_embeddings(k_bg=4)
    net.training_stage = net.embedding_manager.training_stage = "A"
    net.embedding_manager.freeze_bg_token_embeddings(True)
    print("checkpoint", args.checkpoint, ckpt["global_step"])
    net.load_state_dict(ckpt["state_dict"], strict=True)
    net.cuda().eval()
    torch.backends.cudnn.deterministic = True
    for seed in args.seeds:
        for split in ["val", "holdout", "support"]:
            probes = [r for r in rows if r["split"] == split]
            for j in range(0, len(probes), 4):
                batch = []
                ids = probes[j : j + 4]
                group_seed = seed * 1000 + (0 if split == "val" else 100) + j
                random.seed(group_seed)
                torch.manual_seed(group_seed)
                for r in ids:
                    d = args.data / "pairs" / r["key"]
                    base = "proxy" if split == "val" else "base"
                    x = np.asarray(Image.open(d / (base + ".png")).convert("RGB"))
                    m = np.asarray(Image.open(d / "mask.png").convert("L")) > 0
                    batch.append(
                        dict(
                            image=(x / 127.5 - 1).astype(np.float32),
                            mask=m.astype("float32"),
                            name="fabric+" + r["label"],
                            caption=random.choice(imagenet_templates_small).format("*"),
                        )
                    )
                images = net.log_images(
                    default_collate(batch),
                    N=len(batch),
                    sample=False,
                    inpaint=True,
                    unconditional_only=True,
                    ddim_steps=200,
                    cfg_a=3.0,
                    downsample_method="tbf",
                )
                for kind, col in [("ldm", "samples_inpainting"), ("recon", "reconstruction")]:
                    arr = images[col].permute(0, 2, 3, 1)
                    require(arr.isfinite().all(), "Nonfinite LDM pixels")
                    arr = ((arr + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
                    for i, r in enumerate(ids):
                        sub = args.dest / kind / str(seed)
                        sub.mkdir(parents=True, exist_ok=True)
                        output = sub / (r["key"] + ".png")
                        Image.fromarray(arr[i]).save(output)
                        with (args.dest / "records.jsonl").open("a") as fh:
                            print(
                                json.dumps(
                                    dict(
                                        key=r["key"],
                                        split=split,
                                        kind=kind,
                                        seed=seed,
                                        group_seed=group_seed,
                                        caption=batch[i]["caption"],
                                        checkpoint=ckpt["global_step"],
                                        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                                    )
                                ),
                                file=fh,
                            )
                print("LDM batch", seed, split, j + len(batch), flush=True)


if __name__ == "__main__":
    main()
