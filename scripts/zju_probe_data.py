"""Build detector-training conditions using only support masks and fresh normal bases."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from zju_pairs import CLASSES, fingerprint, mark
from zju_protocol import HOLDOUT, SPLITS, TRAIN


def build(data, raw, small, dest):
    orig = json.loads((data / "manifest.json").read_text())
    normals = small / "fabric/train/good/all"
    exclude = {x.stem for x in normals.iterdir()} | {r["base_id"] for r in orig if "base_id" in r}
    seen = {r["rgb_sha256"] for r in orig} | {r["base_sha256"] for r in orig if "base_sha256" in r}
    seen.update(fingerprint(Image.open(p)) for p in normals.glob("*.jpg"))
    dest.mkdir(parents=True, exist_ok=False)
    configs = Path(__file__).resolve().parents[1] / "configs/zju_pilot"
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
            assert len(choices) == count
            for i, num in enumerate(choices):
                x = (
                    Image.open(raw / f"Images/{num}.jpg")
                    .convert("RGB")
                    .resize((256, 256), Image.Resampling.BICUBIC)
                )
                rec = dict(base_id=num, base_sha256=fingerprint(x), label=label, origin="normal/" + split)
                assert rec["base_sha256"] not in seen and num not in exclude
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
    assert len(support) == TRAIN and len(test_normal) == HOLDOUT
    (dest / "manifest.json").write_text(json.dumps(support, indent=2) + "\n")
    (dest / "test_normal.json").write_text(json.dumps(test_normal, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["data", "raw", "small", "dest"]:
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    build(a.data, a.raw, a.small, a.dest)
