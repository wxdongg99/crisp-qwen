"""Reproduce the grayscale 256px normal pool from native ZJU images, with an external backup."""

import argparse
import io
import shutil
from pathlib import Path

from PIL import Image, __version__, features

from crisp_qwen.core.io import atomic_json, atomic_target, require
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.geometry import IMAGE_SIZE
from crisp_qwen.data.zju.cohort_ids import NORMAL_POOL

POOL = Path("fabric/train/good/all")
QUALITY = 95


def resized(path):
    with Image.open(path) as source:
        require(source.mode == "L" and source.size == (512, 512), path)
        return source.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)


def encode(path):
    output = io.BytesIO()
    image = resized(path)
    if path.suffix.lower() == ".png":
        image.save(output, "PNG")
    else:
        image.save(output, "JPEG", quality=QUALITY)
    return output.getvalue()


def replace(path, content):
    with atomic_target(path) as staged:
        staged.write_bytes(content)
        shutil.copymode(path, staged)


def paired_names(native, small):
    names = sorted(p.name for p in (native / POOL).iterdir())
    suffixes = {Path(n).suffix.lower() for n in names}
    require(suffixes in ({".png"}, {".jpg"}), "Mixed or unsupported pool formats")
    require(
        len(names) == NORMAL_POOL and names == sorted(p.name for p in (small / POOL).iterdir()),
        "Different normal pools",
    )
    return names


def verify(native, small):
    names = paired_names(native, small)
    tables = set()
    for name in names:
        dest = small / POOL / name
        png = dest.suffix.lower() == ".png"
        with Image.open(dest) as im:
            im.load()
            require(im.size == IMAGE_SIZE and im.mode == "L", name)
            if png:
                require(
                    im.format == "PNG" and im.tobytes() == resized(native / POOL / name).tobytes(),
                    f"Incorrect PNG pixels for {name}",
                )
            else:
                require(
                    im.format == "JPEG" and dest.read_bytes() == encode(native / POOL / name),
                    f"Incorrect resize or JPEG for {name}",
                )
                tables.add(tuple(im.quantization[0]))
    require(len(tables) <= 1, "Mixed JPEG quantization")
    return len(names)


def rebuild(native, small, backup):
    native, small, backup = (path.resolve() for path in (native, small, backup))
    require(not (native / POOL).samefile(small / POOL), "Input and output coincide")
    require(
        not any(backup == p or p in backup.parents for p in (native, small)), "Use an external backup"
    )
    names = paired_names(native, small)
    fmt = "PNG" if Path(names[0]).suffix.lower() == ".png" else "JPEG"
    planned = {n: encode(native / POOL / n) for n in names}
    for name in names:
        dest = small / POOL / name
        require(dest.is_file() and not dest.is_symlink(), dest)
        with Image.open(dest) as im:
            require(im.size == IMAGE_SIZE and im.format == fmt, dest)
    backup.mkdir(parents=True, exist_ok=False)
    old = backup / "before" / POOL
    shutil.copytree(small / POOL, old)
    records = {}
    for name in names:
        before = digest(old / name)
        require(before == digest(small / POOL / name), name)
        records[name] = dict(native=digest(native / POOL / name), before=before)
    receipt = dict(
        source=str(native),
        destination=str(small),
        format=fmt,
        quality=QUALITY if fmt == "JPEG" else None,
        mode="L",
        size=IMAGE_SIZE,
        resampling="Lanczos",
        pillow=__version__,
        libjpeg=features.version("jpg"),
        files=records,
    )
    atomic_json(backup / "manifest.json", receipt)
    changed = []
    try:
        for name, content in planned.items():
            dest = small / POOL / name
            require(digest(dest) == records[name]["before"], f"Changed during rebuild: {dest}")
            if dest.read_bytes() != content:
                replace(dest, content)
                changed.append(name)
            records[name]["after"] = digest(dest)
        verify(native, small)
        require(
            all(digest(native / POOL / n) == records[n]["native"] for n in names), "Native source changed"
        )
        atomic_json(backup / "manifest.json", dict(receipt, verified=len(names), changed=changed))
    except BaseException:
        for name in changed:
            replace(small / POOL / name, (old / name).read_bytes())
        raise
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument(
        "--apply-with-backup", type=Path, help="Without this flag only verify current files"
    )
    args = parser.parse_args()
    if args.apply_with_backup:
        print("Replaced", rebuild(args.native, args.small, args.apply_with_backup))
    print("Verified", verify(args.native, args.small), "normal images")
