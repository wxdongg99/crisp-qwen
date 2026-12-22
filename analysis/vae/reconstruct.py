"""P0: pair native ZJU masks with the exact pilot inputs, then run frozen VAE round trips."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from crisp_qwen.core.io import atomic_json, read, require
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.data.spec import REAL_IDS

MODELS = {
    "fix": "texture-fix-vae-for-qwen-image-2.1",
    "wan21": "Wan2.1-T2V-1.3B-Diffusers",
    "wan22": "Wan2.2-TI2V-5B-Diffusers",
}
SIZES = (256, 512)


def encoder_ratios(stock, fixed):
    from safetensors import safe_open

    with safe_open(stock, framework="pt") as a, safe_open(fixed, framework="pt") as b:
        require(a.keys() == b.keys(), "Incompatible VAE parameter sets")
        result = {}
        for k in a.keys():
            if k.startswith(("encoder.", "quant_conv.")):
                src, dst = a.get_tensor(k), b.get_tensor(k)
                result[k] = next(
                    (factor for factor in (1, 0.5, 0.25, 0.125) if torch.equal(src * factor, dst)), None
                )
        return result


def grayscale(path):
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def thumbnail_rmse(left, right):
    def down(array):
        return np.asarray(Image.fromarray(array).resize((48, 48), Image.Resampling.BOX), dtype=float)

    return float(np.sqrt(np.mean((down(left) - down(right)) ** 2)))


def prepare(dest, pilot, raw):
    rows = read(pilot / "manifest.json")
    require(
        len(rows) == len(REAL_IDS) and {r["key"]: r["split"] for r in rows} == REAL_IDS, "Changed pilot"
    )

    # Search all annotated images by downsampled mask, independently of defect class order.
    def lookup(i):
        with Image.open(raw / "Annotations/masks" / (i + ".png")) as im:
            arr = np.asarray(im.resize((256, 256), Image.Resampling.NEAREST)) > 0
        return hash_bytes(arr), i

    mapping = {}
    for label in CLASSES:
        groups = read(raw / "ImageSets/Patterns" / (label + ".json"))["defect"]
        ids = sorted({i for part in groups.values() for i in part})
        candidates = defaultdict(list)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for sha, i in pool.map(lookup, ids):
                candidates[sha].append(i)
        for row in rows:
            if row["label"] != label:
                continue
            key = row["key"]
            pair = pilot / "pairs" / key
            x = grayscale(pair / "target.png")
            m = grayscale(pair / "mask.png") > 0
            require(
                hash_bytes(np.repeat(x[..., None], 3, axis=2)) == row["rgb_sha256"]
                and hash_bytes(m) == row["mask_sha256"],
                key,
            )
            matches = candidates[row["mask_sha256"]]
            require(len(matches) == 1, f"Non-unique native mask: {key}, {matches}")
            native = matches[0]
            y = grayscale(raw / "Images" / (native + ".jpg"))
            mask = grayscale(raw / "Annotations/masks" / (native + ".png")) > 0
            require(y.shape == mask.shape == (512, 512) and mask.any(), native)
            mapping[key] = dict(
                key=key,
                label=label,
                split=row["split"],
                native=native,
                area256=int(m.sum()),
                area512=int(mask.sum()),
                thumbnail_rmse=thumbnail_rmse(x, y),
                **{k: hash_bytes(v) for k, v in dict(x256=x, m256=m, x512=y, m512=mask).items()},
            )
            np.savez(dest / (key + ".npz"), x256=x, m256=m, x512=y, m512=mask)
    require(len(set(r["native"] for r in mapping.values())) == len(rows), "Reused native input")
    ordered = sorted(mapping.values(), key=lambda r: (r["area256"], r["key"]))
    for i, r in enumerate(ordered):
        r["small"] = i < int(np.ceil(0.2 * len(rows)))
    atomic_json(dest / "pairs.json", list(mapping.values()))
    print("paired", len(rows), "max thumbnail rmse", max(r["thumbnail_rmse"] for r in ordered))


def load_inputs(root, size, records):
    images, masks = [], []
    for r in records:
        with np.load(root / (r["key"] + ".npz")) as pair:
            for k, items in [("x", images), ("m", masks)]:
                name = f"{k}{size}"
                require(hash_bytes(pair[name]) == r[name], r["key"])
                items.append(pair[name])
    return np.stack(images), np.stack(masks)


def encode(vae, images, rgba):
    x = (images.float() / 127.5 - 1)[:, None, None].expand(-1, 3, -1, -1, -1)
    if rgba:
        x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    posterior = vae.encode(x.contiguous().to(device="cuda", dtype=vae.dtype)).latent_dist
    return posterior.mode().contiguous(), posterior.logvar.float().cpu()


def decode(vae, z):
    y = vae.decode(z.contiguous(), return_dict=False)[0]
    require(torch.isfinite(y).all() and y.size(2) == 1, "Invalid decoded frame")
    return y[:, :, 0].float().clamp(-1, 1).cpu()


@torch.inference_mode()
def reconstruct(args, name):
    import diffusers
    from diffusers import AutoencoderKLQwenImage21, AutoencoderKLWan

    rgba = name in ("qwen", "fix")
    cls = AutoencoderKLQwenImage21 if rgba else AutoencoderKLWan
    path = args.model / "vae" if name == "qwen" else args.weights / MODELS[name]
    suffix = "" if args.precision == "bf16" else "-fp32"
    out = args.root / (name + suffix)
    out.mkdir()
    rows = read(args.root / "inputs/pairs.json")
    vae = cls.from_pretrained(
        str(path), torch_dtype=torch.bfloat16 if not suffix else torch.float32, local_files_only=True
    )
    vae.eval().requires_grad_(False).cuda()
    info = dict(
        name=name,
        dtype=str(vae.dtype),
        torch=str(torch.__version__),
        diffusers=diffusers.__version__,
        config=digest(path / "config.json"),
        weight=digest(path / "diffusion_pytorch_model.safetensors"),
        input_sha=digest(args.root / "inputs/pairs.json"),
        batch=args.batch,
    )
    if name == "fix" and not suffix:
        weights = "diffusion_pytorch_model.safetensors"
        atomic_json(
            args.root / "encoder-ratios.json",
            encoder_ratios(args.model / "vae" / weights, path / weights),
        )
    print(info, flush=True)
    for size in SIZES:
        images, _ = load_inputs(args.root / "inputs", size, rows)
        # Constant images and zero latents expose decoder patterns without fabric texture.
        flat = np.stack([np.full_like(images[0], v) for v in (32, 64, 96, 128, 160, 192)])
        outputs, latents, logvars = [], [], []
        for batch in torch.from_numpy(np.concatenate([images, flat])).split(args.batch):
            z, logvar = encode(vae, batch, rgba)
            logvars.append(logvar)
            y = decode(vae, z)
            require(y.shape[-2:] == (size, size), "Unexpected reconstruction shape")
            outputs.append(y)
            latents.append(z.float().cpu())
        z = torch.cat(latents)
        y = torch.cat(outputs)
        logvar = torch.cat(logvars)
        require(y.size(1) == (4 if rgba else 3), "Wrong number of channels")
        # Store the BF16 outputs exactly as raw float32 for the independent LPIPS process.
        np.save(out / f"recon{size}.npy", y.numpy())
        np.save(
            out / f"zero{size}.npy",
            decode(vae, torch.zeros_like(z[:1], device="cuda", dtype=vae.dtype)).numpy(),
        )
        if name == "qwen":
            np.save(out / f"z{size}.npy", z.numpy())
            np.save(out / f"logvar{size}.npy", logvar.numpy())
        meta = dict(
            shape=list(z.shape),
            alpha_min=float(y[:, 3].min()) if rgba else None,
            recon_sha=digest(out / f"recon{size}.npy"),
        )
        if name == "fix":
            original = args.root / ("qwen" + suffix)
            require(
                read(original / "identity.json")["config"] == info["config"], "Check latent normalization"
            )
            old = torch.from_numpy(np.load(original / f"z{size}.npy"))
            require(old.shape == z.shape, "Mismatched latent shape")
            delta = (old - z)[: len(rows)]
            variance_delta = (
                logvar[: len(rows)]
                - torch.from_numpy(np.load(original / f"logvar{size}.npy"))[: len(rows)]
            )
            cross = torch.cat([decode(vae, b.cuda().to(vae.dtype)) for b in old.split(args.batch)])
            meta.update(
                max_logvar_delta=variance_delta.abs().max().item(),
                equal_latents=torch.equal(old[: len(rows)], z[: len(rows)]),
                max_latent_delta=float(delta.abs().max()),
                latent_relative_rms=float(delta.norm() / old[: len(rows)].norm()),
                latent_ratio=float(z[: len(rows)].double().norm() / old[: len(rows)].double().norm()),
                max_cross_decode_delta_255=float((cross - y)[: len(rows)].abs().max() * 127.5),
            )
            if not torch.equal(cross, y):
                np.save(out / f"cross{size}.npy", cross.numpy())
        info[str(size)] = meta
        print(size, meta, flush=True)
    atomic_json(out / "identity.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/Qwen-Image-2.1"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--raw", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("tasks", nargs="+", choices=["prepare", "qwen", *MODELS])
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for task in a.tasks:
        if task == "prepare":
            (a.root / "inputs").mkdir(parents=True)
            prepare(a.root / "inputs", a.pilot, a.raw)
        else:
            reconstruct(a, task)
