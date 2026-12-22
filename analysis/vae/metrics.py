"""P0 measurements on raw reconstructions, flat controls and already-rendered 8-bit outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from analysis.vae.reconstruct import SIZES, load_inputs
from PIL import Image

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv


def spectrum(delta):
    """Power in the exact checkerboard bin in 8-bit units, with separate stripe controls."""
    h, w = delta.shape
    require(h % 32 == w % 32 == 0, "Use dimensions divisible by 32")
    row = (1.0 - 2 * (np.arange(h) % 2))[:, None]
    col = (1.0 - 2 * (np.arange(w) % 2))[None, :]
    checker = delta * row * col
    a = float(checker.mean())
    tile = checker.reshape(h // 32, 32, w // 32, 32).mean((1, 3))
    ft = np.fft.rfft2(checker) / delta.size
    # Signed modulation shifts Nyquist x Nyquist to DC. Exclude DC from the nearby noise floor.
    ring = np.abs(ft[np.r_[-4:5], :5]) ** 2
    local_floor = (ring[:, 0].sum() - ring[4, 0] + 2 * ring[:, 1:].sum()) / 80
    return dict(
        phase=a,
        amplitude=abs(a),
        energy=a * a,
        stripes=float((delta * row).mean() ** 2 + (delta * col).mean() ** 2),
        nearby=float(local_floor),
        tile_rms=float(np.sqrt(np.mean(tile**2))),
        energy_pct=float(100 * a * a / max(np.mean(delta**2), 1e-20)),
    )


def measure(original, decoded):
    error = decoded - original
    stats = spectrum(error)
    stats.update(
        input_amp=spectrum_fast(original),
        output_amp=spectrum_fast(decoded),
        gray_mae=float(np.abs(error).mean()),
    )
    return stats


def spectrum_fast(x):
    a, b = x[::2], x[1::2]
    return abs(float((a[:, ::2] - a[:, 1::2] - b[:, ::2] + b[:, 1::2]).mean() / 4))


def regions(rgb, target, mask, perceptual):
    delta = rgb - target[None]
    values = {}
    for label, part in (("fg", mask), ("bg", ~mask), ("all", np.ones_like(mask))):
        d = delta[:, part]
        values[label + "_mae"] = float(np.abs(d).mean())
        values[label + "_psnr"] = float(10 * np.log10(255**2 / max((d * d).mean(), 1e-20)))
        values[label + "_lpips"] = float(perceptual[part].mean())
    return values


def alex_metric():
    """Use a known AlexNet cache entry, including the default when TORCH_HOME differs."""
    import lpips

    original = torch.hub.get_dir()
    for hub in (Path(original), Path.home() / ".cache/torch/hub"):
        weights = hub / "checkpoints/alexnet-owt-7be5be79.pth"
        if (
            weights.is_file()
            and digest(weights) == "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
        ):
            try:
                torch.hub.set_dir(str(hub))
                return lpips.LPIPS(net="alex", spatial=True, version="0.1").eval().requires_grad_(False)
            finally:
                torch.hub.set_dir(original)
    raise FileNotFoundError("Verified AlexNet weights missing. Pre-cache them before running LPIPS.")


@torch.inference_mode()
def evaluate(a):
    model = alex_metric().cuda()
    src = a.root / "inputs"
    inputs = read(src / "pairs.json")
    records, controls = [], []
    for size in SIZES:
        x, masks = load_inputs(src, size, inputs)
        for name in a.models:
            folder = a.root / name
            meta = read(folder / "identity.json")
            path = folder / f"recon{size}.npy"
            require(
                meta["input_sha"] == digest(src / "pairs.json")
                and meta[str(size)]["recon_sha"] == digest(path),
                path,
            )
            y = np.load(path, mmap_mode="r")
            for j in range(0, len(inputs), 8):
                stop = min(j + 8, len(inputs))
                ref = (
                    torch.from_numpy(x[j:stop]).float().cuda().unsqueeze(1).expand(-1, 3, -1, -1) / 127.5
                    - 1
                )
                rec = torch.from_numpy(y[j:stop, :3].copy()).cuda()
                lp = model(ref, rec)[:, 0].cpu().numpy()
                require(np.isfinite(lp).all(), "Non-finite LPIPS")
                for i in range(j, stop):
                    r = inputs[i]
                    rgb = (y[i, :3].astype(np.float64) + 1) * 127.5
                    gray = rgb.mean(0)
                    stats = measure(x[i].astype(float), gray)
                    stats["png_amplitude"] = spectrum_fast(np.rint(rgb).mean(0) - x[i])
                    stats.update(regions(rgb, x[i], masks[i], lp[i - j]))
                    records.append(
                        dict(
                            model=name,
                            size=size,
                            key=r["key"],
                            label=r["label"],
                            split=r["split"],
                            area=int(masks[i].sum()),
                            small=r["small"],
                            **stats,
                        )
                    )
            for index, gray in enumerate((32, 64, 96, 128, 160, 192), len(inputs)):
                result = (y[index, :3].astype(float).mean(0) + 1) * 127.5
                controls.append(dict(size=size, model=name, input=str(gray), **spectrum(result - gray)))
            zero = np.load(folder / f"zero{size}.npy")[0, :3].astype(float).mean(0) * 127.5
            controls.append(
                dict(size=size, model=name, input="zero_latent", **spectrum(zero - zero.mean()))
            )
            print(name, size, len(records), flush=True)
    write_csv(a.root / (a.tag + ".csv"), records)
    write_csv(a.root / (a.tag + "_controls.csv"), controls)


def generated(mixed, directory, tag, setting):
    data = mixed / "data"
    rows = read(data / "preview.json")
    launch = read(directory / "launch.json")
    require(launch["input_sha"] == digest(data / "preview.json"), "Mismatched preview")
    ledger = {}
    for record in map(json.loads, (directory / "records.jsonl").read_text().splitlines()):
        cfg = record["cfg"] if "cfg" in record else f"cfg-{record['scale']:g}"
        if cfg == setting:
            require(record["key"] not in ledger, "Duplicate render")
            ledger[record["key"]] = record
    require(len(ledger) == len(rows), "Incomplete renders")
    for row in rows:
        key = row["key"]
        rec = ledger[key]
        path = directory / setting / (key + ".png")
        require(
            digest(path) == rec["sha256"]
            and all(rec[k] == row[k] for k in ("seed", "mask_sha", "guide_sha")),
            key,
        )
        base = data / "pairs" / key / "base.png"
        require(digest_pixels(base) == row["base_sha"], key)
        yield dict(model=tag, key=key, label=row["label"], **measure(mean_rgb(base), mean_rgb(path)))


def mean_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=float).mean(2)


def digest_pixels(path):
    import hashlib

    return hashlib.sha256(Image.open(path).convert("RGB").tobytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--models", nargs="+", default=["qwen", "fix", "wan21", "wan22"])
    p.add_argument("--tag", default="metrics")
    p.add_argument("--mixed", type=Path)
    p.add_argument("--shared", type=Path)
    p.add_argument("--patterns", type=Path)
    args = p.parse_args()
    evaluate(args)
    if args.mixed:
        output = []
        for tag, directory, setting in [
            ("lora2k", args.mixed / "adam_2k_sweep", "cfg-3"),
            ("shared8k", args.shared / "preview8k", "cfg-3-3"),
            ("pattern2k", args.patterns / "preview2k", "cfg-3-3"),
        ]:
            output.extend(generated(args.mixed, directory, tag, setting))
        write_csv(args.root / "generated.csv", output)
