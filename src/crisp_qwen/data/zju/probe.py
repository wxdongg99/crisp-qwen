"""Build detector-training conditions using only support masks and fresh normal bases."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.core.io import staged_dir, require
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.images import fingerprint, mark
from crisp_qwen.data.zju.pairs import normal_rgb
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.data.zju.cohort_ids import HOLDOUT, TRAIN
from crisp_qwen.data.spec import SPLITS


def build(data, raw, small, dest):
    orig = json.loads((data / "manifest.json").read_text())
    kernels = {r.get("normal_resample", "bicubic") for r in orig}
    require(len(kernels) == 1 and kernels <= {"lanczos", "bicubic"}, "Inconsistent normal resampling")
    kernel = kernels.pop()
    normals = small / "fabric/train/good/all"
    exclude = {x.stem for x in normals.iterdir()} | {r["base_id"] for r in orig if "base_id" in r}
    seen = {r["rgb_sha256"] for r in orig} | {r["base_sha256"] for r in orig if "base_sha256" in r}
    seen.update(
        fingerprint(Image.open(p))
        for p in normals.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    dest.mkdir(parents=True, exist_ok=False)
    configs = CONFIGS / "zju_pilot"
    for path in configs.glob("*protocol.json"):
        shutil.copyfile(path, dest / path.name)
    support = []
    test_normal = []
    for label in CLASSES:
        ids = json.loads((raw / f"ImageSets/Patterns/{label}.json").read_text())["normal"]
        examples = [r for r in orig if r["label"] == label and r["split"] == "train"]
        for split, count in [("train", len(SPLITS["train"])), ("test", len(SPLITS["holdout"]))]:
            choices = sorted(
                set(ids[split]) - exclude,
                key=lambda x: hashlib.sha256(f"loc/23/{label}/{x}".encode()).hexdigest(),
            )[:count]
            require(len(choices) == count, "Insufficient eligible backgrounds")
            for i, num in enumerate(choices):
                x = normal_rgb(raw / f"Images/{num}.jpg", kernel)
                rec = dict(base_id=num, base_sha256=fingerprint(x), label=label, origin="normal/" + split)
                require(
                    rec["base_sha256"] not in seen and num not in exclude, "Duplicate or excluded normal"
                )
                seen.add(rec["base_sha256"])
                exclude.add(num)
                if split == "test":
                    out = dest / "test_normal"
                    out.mkdir(exist_ok=True)
                    x.save(out / (num + ".png"))
                    test_normal.append(rec)
                    continue
                r = examples[i]
                folder = dest / "pairs" / r["key"]
                folder.mkdir(parents=True)
                m = Image.open(data / "pairs" / r["key"] / "mask.png").convert("L")
                m.save(folder / "mask.png")
                x.save(folder / "base.png")
                mark(x, np.asarray(m) > 0).save(folder / "base_guide.png")
                rec.update(
                    split="support", key=r["key"], mask_sha256=r["mask_sha256"], caption=r["caption"]
                )
                support.append(rec)
    require(len(support) == TRAIN and len(test_normal) == HOLDOUT, "Wrong support or normal test count")
    (dest / "manifest.json").write_text(json.dumps(support, indent=2) + "\n")
    (dest / "test_normal.json").write_text(json.dumps(test_normal, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "raw", "small", "dest"]:
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    with staged_dir(a.dest, create=False) as dest:
        build(a.data, a.raw, a.small, dest)


if __name__ == "__main__":
    main()
