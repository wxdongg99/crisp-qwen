"""Prepare aligned image/mask views with either diagnostic area pooling or CRISP LFP."""

import argparse
import hashlib
import inspect
import json
import math
import random
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from crisp_qwen.data.spec import ZJU_PANEL, panel_for
from crisp_qwen.generation.qwen.augment import (
    CRISP,
    CRISP_V2,
    DYNAMIC,
    DEFAULT_PROBABILITY,
    LEGACY,
    MODES,
    crisp_plan,
    fresh_views,
    protect_support,
)
from crisp_qwen.core.hashing import digest as digest
from crisp_qwen.core.io import read, require, locked, staged_dir
from crisp_qwen.data.zju.cohort_ids import prompt_for
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.core.geometry import GRID, IMAGE_SIZE, SIZE
from crisp_qwen.data.spec import REAL_IDS

FLOW = read(CONFIGS / "zju_lfp_8k.json")["schedule"]


def snapshot_steps(total, profile="lora"):
    """Keep early checks and cadence shared by the trainer and reference audits."""
    if isinstance(profile, bool):  # Legacy positional API
        profile = "tail" if profile else "lora"
    schedule = FLOW[profile]
    every = schedule["every"]
    if total < 1 or every < 1:
        raise ValueError("Expected positive optimizer and snapshot intervals")
    early = {k for k in schedule["early"] if 0 < k <= total}
    return sorted(early | set(range(every, total + 1, every)) | {total})


def view_slots(views, seed, per_pattern, probability=DEFAULT_PROBABILITY, *, panel=ZJU_PANEL):
    """Keep the old source order, including the partial last cycle for class routing."""
    require(views > 0, "At least one training view required")
    n = len(panel.train)
    if per_pattern is None:
        return [(src, v) for src in range(n) for v in range(views)]
    require(per_pattern > 0, "Expected positive steps per pattern")
    count = panel.visits(per_pattern)
    slots, _ = crisp_plan(make_order(n, views, count, seed), views, seed, probability, sources=n)
    return slots


def validate_views(
    rows, views, *, seed=23, per_pattern=None, probability=DEFAULT_PROBABILITY, panel=ZJU_PANEL
):
    slots = view_slots(views, seed, per_pattern, probability, panel=panel)
    keys = panel.train
    expected = [("train", keys[src], v) for src, v in slots]
    expected.extend(("val", k, 0) for k in panel.val)
    if [(r["split"], r["key"], r["view"]) for r in rows] != expected:
        raise ValueError("Unexpected dataset splits, duplicate images or reordered augmentations")
    return len(slots)


def validate_manifest(meta):
    require(meta.get("projection", "lfp") in ("lfp", "area"), "Unknown mask projection")
    mode = meta.get("augmentation", LEGACY)
    budget = meta.get("steps_per_pattern")
    require(mode in MODES and (mode in DYNAMIC) == (budget is not None), "Invalid augmentation plan")
    require(
        mode in DYNAMIC or "augment_probability" not in meta,
        "Legacy views cannot use a per-step probability",
    )
    return validate_views(
        meta["rows"],
        meta["views"],
        panel=panel_for(meta),
        seed=meta["seed"],
        per_pattern=budget,
        probability=meta.get("augment_probability", DEFAULT_PROBABILITY),
    )


def make_order(n, views, steps, seed):
    """Every 24 updates use each source once, every cycle visits each view once."""
    rng = random.Random(seed)
    order = []
    while len(order) < steps:
        schedules = [rng.sample(range(views), views) for _ in range(n)]
        for j in range(views):
            order.extend(i * views + schedules[i][j] for i in rng.sample(range(n), n))
    return order[:steps]


def augment(rgb, mask, i, seed):
    """First four views are the identity and flips. Further crops retain the whole GT."""
    rng = random.Random(seed * 10000 + i)
    axes = tuple(k for k in (0, 1) if (i >> k) & 1)
    x = np.flip(rgb, axes).copy()
    m = np.flip(mask, axes).copy()
    spec = dict(flip=list(axes), view=i)
    if i >= 4:
        ys, xs = np.where(m)
        side = max(rng.randint(206, 254), int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1)

        def start(coords):
            return rng.randint(max(0, int(coords.max()) + 1 - side), min(SIZE - side, int(coords.min())))

        x0, y0 = start(xs), start(ys)
        crop = (x0, y0, x0 + side, y0 + side)
        rs = getattr(Image, "Resampling", Image)
        x = np.asarray(Image.fromarray(x).crop(crop).resize(IMAGE_SIZE, rs.BICUBIC))
        m = np.asarray(Image.fromarray(m.astype("uint8")).crop(crop).resize(IMAGE_SIZE, rs.NEAREST)) > 0
        gain = rng.uniform(0.92, 1.08)
        offset = rng.uniform(-4.0, 4.0)
        x = np.clip(np.rint(x.astype("float32") * gain + offset), 0, 255).astype("uint8")
        spec.update(crop=crop, gain=gain, offset=offset)
    if not m.any() or m.all():
        raise ValueError("Invalid augmented region")
    return x, m, spec


def reduce_mask(support):
    if support.shape[1:] != (1, 32, 32):
        raise ValueError("Expected original 32x32 LFP support")
    return F.avg_pool2d(support.float(), 2).flatten(1)


def region_losses(squared, mask):
    """Per-image global, foreground and background MSE on [B, tokens, channels]."""
    errors = squared.mean(-1)
    whole = errors.mean(1)

    def weighted(w):
        area = w.sum(1)
        return torch.where(area > 0, (errors * w).sum(1) / area.clamp_min(1e-8), whole)

    return whole, weighted(mask), weighted(1 - mask)


def area_coverage(raw):
    """Exact foreground fraction of each Qwen token, independent of the CRISP autoencoder."""
    require(tuple(raw.shape[1:]) == (1, *IMAGE_SIZE), "Unexpected source mask size")
    return F.avg_pool2d(raw.float(), SIZE // GRID).flatten(1)


def source_info(data):
    path = data / "unit.json"
    return {"unit": read(path)} if path.is_file() else {}


def examples(
    data, views, seed, per_pattern=None, probability=DEFAULT_PROBABILITY, mode=CRISP, *, device="cpu"
):
    info = source_info(data)
    panel = panel_for(info)
    slots = view_slots(views, seed, per_pattern, probability, panel=panel)
    manifest = read(data / "manifest.json")
    unit = info.get("unit")
    expected = REAL_IDS if unit is None else {k: g for g in ("train", "val", "holdout") for k in unit[g]}
    require(
        len(manifest) == len(expected) == len({r["rgb_sha256"] for r in manifest})
        and {r["key"]: r["split"] for r in manifest} == expected,
        "Expected distinct raw targets for the full cohort",
    )
    by_key = {r["key"]: r for r in manifest}
    for split, keys in [("train", panel.train), ("val", panel.val)]:
        rows = [by_key[k] for k in keys]
        sources = []
        for r in rows:
            p = data / "pairs" / r["key"]
            rgb = np.asarray(Image.open(p / "target.png").convert("RGB"))
            m = np.asarray(Image.open(p / "mask.png").convert("L")) > 0
            for image, key in [(rgb, "rgb_sha256"), (m, "mask_sha256")]:
                if hashlib.sha256(image.tobytes()).hexdigest() != r[key]:
                    raise ValueError(f"Changed input {p}")
            if r["caption"] != (unit["caption"] if unit else prompt_for(r["label"])) or r["label"] != (
                unit["label"] if unit else r["key"].split("_")[0]
            ):
                raise ValueError("Unexpected prompt")
            sources.append((rgb, m, dict(key=r["key"], caption=r["caption"], split=split)))
        if split == "val":
            for rgb, m, row in sources:
                yield rgb, m, dict(row, view=0, flip=[])
        elif per_pattern is not None:
            yield from fresh_views(sources, slots, seed, mode, device=device)
        else:
            for j, i in slots:
                rgb, m, row = sources[j]
                x, mask, view = augment(rgb, m, i, seed * 100 + j)
                yield x, mask, dict(row, **view)


@torch.no_grad()
def project(raw, config, checkpoint):
    """Use identical Stage-A VAE and TBF settings for training and synthesis."""
    from ldm.models.diffusion.ddpm import LatentDiffusion
    from ldm.models.diffusion.lfp import tbf_resize_mask
    from ldm.util import instantiate_from_config
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config).model.params
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    vae = instantiate_from_config(cfg.first_stage_config)
    prefix = "first_stage_model."
    vae.load_state_dict(
        {k[len(prefix) :]: v for k, v in state["state_dict"].items() if k.startswith(prefix)}, strict=True
    )
    vae.eval().requires_grad_(False).cuda()
    projector = SimpleNamespace(
        first_stage_model=vae, scale_factor=cfg.scale_factor, force_lfp_mask=False
    )
    blocks = []
    for part in raw.split(8):
        blocks.append(
            LatentDiffusion._resize_mask_to_latent(
                projector, part.cuda(), target_size=32, downsample_method="tbf"
            ).cpu()
        )
    full = torch.cat(blocks)
    soft = reduce_mask(full)
    if not torch.equal(soft.mean(1), full.flatten(1).mean(1)) or not ((full == 0) | (full == 1)).all():
        raise ValueError("Invalid LFP support")
    return (
        full,
        soft,
        dict(
            ckpt_step=state["global_step"],
            config_sha256=digest(config),
            scale=float(cfg.scale_factor),
            ldm_sources={
                f.__name__: digest(Path(inspect.getfile(f))) for f in [tbf_resize_mask, LatentDiffusion]
            },
        ),
    )


def augmentation_device(mode, requested):
    available = mode == CRISP_V2 and torch.cuda.is_available() and find_spec("triton") is not None
    if requested == "cuda":
        require(available, "--augment-device cuda needs crisp-v2, CUDA and Triton")
    return "cuda" if available and requested != "cpu" else "cpu"


def build(args):
    path = args.out
    with locked(path.with_name(path.name + ".lock")):
        return _build(args)


def _build(args):
    budget = args.steps_per_pattern if args.augmentation in DYNAMIC else None
    probability = args.augment_probability
    if probability is None:
        probability = DEFAULT_PROBABILITY
    else:
        require(budget is not None, "--augment-probability requires CRISP augmentation")
        require(0 <= probability <= 1, "Expected --augment-probability between 0 and 1")
    if args.out.exists():
        raise FileExistsError(args.out)
    device = augmentation_device(args.augmentation, args.augment_device)
    print("augmentation", args.augmentation, "device", device, flush=True)
    xs, masks, meta = zip(
        *examples(args.data, args.views, args.seed, budget, probability, args.augmentation, device=device)
    )
    raw = torch.from_numpy(np.stack(masks))[:, None].float()
    area = args.projection == "area"
    if area:
        soft = area_coverage(raw)
        projection = dict(projection="area")
    else:
        full, soft, projection = project(raw, args.config, args.checkpoint)
    if not area and args.augmentation in DYNAMIC:
        projection["recovered"] = protect_support(raw, full, soft, meta)
        soft = reduce_mask(full)
    for row, p, s in zip(meta, raw, soft):
        row.update(
            raw=int(p.sum()),
            bilinear=not area and bool(p.mean() > 0.2),
            coverage=float(s.mean()),
            active=int((s > 0).sum()),
        )
    with staged_dir(args.out) as stage:
        arrays = stage / "views.npz"
        np.savez(
            arrays,
            target=np.stack(xs),
            mask=raw[:, 0].bool().numpy(),
            **({} if area else {"lfp32": full[:, 0].bool().numpy()}),
            coverage=soft.numpy(),
        )
        manifest = dict(
            views=args.views,
            seed=args.seed,
            **projection,
            **source_info(args.data),
            source_sha256=digest(args.data / "manifest.json"),
            arrays_sha256=digest(arrays),
            rows=meta,
        )
        if args.augmentation != LEGACY:
            manifest.update(
                augmentation=args.augmentation, steps_per_pattern=budget, augment_probability=probability
            )
        validate_manifest(manifest)
        (stage / "views.json").write_text(json.dumps(manifest, indent=2))
    for split in ("train", "val"):
        rows = [r for r in meta if r["split"] == split]
        print(
            split,
            len(rows),
            "bilinear",
            sum(r["bilinear"] for r in rows),
            "empty",
            sum(r["active"] == 0 for r in rows),
            args.projection + " fraction",
            np.percentile([r["coverage"] for r in rows], [0, 25, 50, 75, 95, 100]),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projection", choices=("lfp", "area"), default="lfp")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--config", type=Path)
    for name in ("data", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--augmentation",
        choices=MODES,
        default=CRISP_V2,
        help="crisp-v2: full-circle, defect-preserving transforms with brightness jitter. crisp and legacy reproduce earlier runs.",
    )
    p.add_argument(
        "--augment-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Geometry only. Auto uses CUDA for crisp-v2 if available. LFP still uses the GPU.",
    )
    p.add_argument(
        "--augment-probability",
        type=float,
        metavar="P",
        help=f"Probability of a fresh paired transform per training visit (CRISP only, default {DEFAULT_PROBABILITY}).",
    )
    p.add_argument(
        "--views",
        type=int,
        default=24,
        help="Source shuffle cycle (legacy mode: views per training image)",
    )
    p.add_argument(
        "--steps-per-pattern",
        type=int,
        default=math.ceil(FLOW["steps"] / len(CLASSES)),
        help="CRISP cache budget. Rebuild for a longer training schedule.",
    )
    p.add_argument("--seed", type=int, default=23)
    args = p.parse_args()
    if (args.projection == "lfp" and not (args.config and args.checkpoint)) or (
        args.projection == "area" and (args.config or args.checkpoint)
    ):
        p.error("Only --projection lfp requires --config and --checkpoint")
    build(args)
