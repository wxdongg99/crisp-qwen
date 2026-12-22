"""Reconstruct the exact new_crisp editing conditions from archived, numbered triples."""

import io
import hashlib
import shutil
from functools import lru_cache
from pathlib import Path
from PIL import Image, JpegImagePlugin, features, __version__ as pillow_version
import numpy as np
from crisp_qwen.data.spec import component
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require


def codec():
    return dict(pillow=pillow_version, jpeg=features.version("jpg"))


def same_jpeg(ori, base, sha, path, record):
    if digest(path) == sha:
        return True
    # Missing provenance provides no evidence that changing the tolerance is safe.
    if (
        not isinstance(record, dict)
        or not all(record.get(f) for f in codec())
        or all(record[k] == v for k, v in codec().items())
    ):
        return False
    buf = io.BytesIO()
    base.save(buf, "JPEG")
    with Image.open(buf) as local:
        if (
            local.size != ori.size
            or local.quantization != ori.quantization
            or JpegImagePlugin.get_sampling(ori) != JpegImagePlugin.get_sampling(local)
        ):
            return False
        delta = np.abs(
            np.array(local.convert("RGB"), dtype=np.int16) - np.array(ori.convert("RGB"), dtype=np.int16)
        )
        return delta.max() <= 8 and delta.mean() <= 1.0


def find_archive(root, category, label):
    candidates = []
    for parent in dict.fromkeys([root / category / category, root / category, root]):
        if not parent.is_dir():
            continue
        for p in sorted(parent.iterdir()):
            if not p.is_dir() or not (p.name == label or p.name.startswith(label + "_")):
                continue
            first = p / "sample_meta/0.json"
            if first.is_file():
                record = read(first)
                if record.get("sample") == category and record.get("anomaly") == label:
                    candidates.append(p)
        if candidates:
            break
    require(
        len(candidates) == 1,
        f"Expected exactly one CRISP archive for {category}/{label}, found {len(candidates)} in {root}",
    )
    return candidates[0]


def archived_file(folder, number):
    files = [p for p in folder.glob(f"{number}.*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    require(len(files) == 1, f"Missing or ambiguous archive slot {folder}/{number}")
    return files[0]


@lru_cache(maxsize=128)
def normal_pixels(path, source_sha):
    with Image.open(path) as image:
        base = image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    b = io.BytesIO()
    base.save(b, "JPEG")
    return base, hashlib.sha256(b.getvalue()).hexdigest()


def replay(archive, reference, unit, normal, masks, count, minimum, binary):
    category, label = unit["category"], unit["label"]
    saved = find_archive(archive, category, label)
    normal = {
        str(
            Path(category)
            / "train"
            / "good"
            / p.relative_to(next(q for q in p.parents if q.name == "good"))
        ): p
        for p in normal
    }
    inventory = {p.name: p for p in masks}
    for part in ("image", "mask", "ori"):
        (reference / part).mkdir(parents=True)
    for i in range(count):
        meta = saved / "sample_meta" / f"{i}.json"
        slot = read(meta)
        require(
            slot["sample"] == category and slot["anomaly"] == label and slot["normal_path"] in normal,
            f"Wrong normal or label in {meta}",
        )
        name = component(slot["source_mask_path"])
        require(
            name in inventory,
            f"Missing source mask {name} for {meta}. Check --masks against the original CRISP bank.",
        )
        src = normal[slot["normal_path"]]
        mask = inventory[name]
        files = {part: archived_file(saved / part, i) for part in ("image", "mask", "ori")}
        base, jpeg_sha = normal_pixels(src, digest(src))
        with Image.open(files["ori"]) as ori:
            same = (
                same_jpeg(ori, base, jpeg_sha, files["ori"], slot.get("jpeg_codec"))
                if ori.format == "JPEG"
                else np.array_equal(ori.convert("RGB"), base)
            )
            require(same, f"Archived normal does not match training pixels at {meta}")
        region = binary(mask, allow_empty=True)
        require(
            region.size == base.size and np.array_equal(region, binary(files["mask"], allow_empty=True)),
            f"Archived mask differs from its source at {meta}. Check --masks.",
        )
        pixels = np.count_nonzero(region)
        require(
            minimum <= pixels < 256**2,
            f"Invalid mask area {pixels} at {meta}. Cannot skip or replace paired slots.",
        )
        with Image.open(files["image"]) as im:
            require(
                im.size == base.size and im.format in ("JPEG", "PNG"), f"Invalid archived image {meta}"
            )
            im.verify()
        for kind, path in files.items():
            (reference / kind / f"{i:04d}{path.suffix.lower()}").symlink_to(path.absolute())
        yield (
            src,
            mask,
            base,
            region,
            dict(
                reference_image_sha=digest(files["image"]),
                archived_ori_sha=digest(files["ori"]),
                reference_mask_sha=digest(files["mask"]),
                sample_meta_sha=digest(meta),
            ),
        )


def pair_images(raw, reference, dest, labels):
    """Encode a separate copy under the archived image codec. Never change raw PNGs."""
    for label in labels:
        src = raw / label
        target = dest / label
        for part in ("image", "mask", "ori"):
            (target / part).mkdir(parents=True)
        originals = sorted((src / "image").glob("*.png"))
        require(originals, "Missing Qwen samples")
        for i, file in enumerate(originals):
            require(file.name == f"{i:04d}.png", "Missing Qwen slot")
            paths = {
                part: archived_file(reference / label / part, file.stem)
                for part in ("image", "mask", "ori")
            }
            with Image.open(paths["mask"]) as mask, Image.open(src / "mask" / file.name) as qmask:
                require(
                    np.array_equal(np.asarray(mask.convert("L")) >= 128, np.asarray(qmask) > 0),
                    "Unpaired evaluation mask",
                )
            for part in ("mask", "ori"):
                shutil.copyfile(paths[part], target / part / paths[part].name)
            dst = target / "image" / paths["image"].name
            with Image.open(file) as im, Image.open(paths["image"]) as ref:
                require(im.size == ref.size == (256, 256), "Mismatched paired dimensions")
                rgb = im.convert("RGB")
                if ref.format == "JPEG":
                    subsampling = JpegImagePlugin.get_sampling(ref)
                    rgb.save(dst, "JPEG", qtables=ref.quantization, subsampling=subsampling)
                    with Image.open(dst) as result:
                        require(
                            result.quantization == ref.quantization
                            and JpegImagePlugin.get_sampling(result) == subsampling,
                            "JPEG mismatch",
                        )
                else:
                    rgb.save(dst, "PNG")
