"""Prepare and audit the four-pattern ZJU classifier inputs for the full CFG sweep."""

import argparse
import json
from collections import Counter
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from zju_full_bank import require, read
from zju_maskbank import digest, validate_rotation
from zju_pairs import CLASSES, fingerprint, interpolate


def class_order(n, repeat, batch_size, epochs):
    """Reproduce a shuffled DataLoader of repeated examples with no random transforms."""
    require(n * repeat % batch_size == 0, "Batch must divide the repeated dataset")
    loader = torch.utils.data.DataLoader(
        range(n * repeat), batch_size=n * repeat, shuffle=True, num_workers=0
    )
    return torch.stack([next(iter(loader)) % n for _ in range(epochs)]).view(epochs, -1, batch_size)


def learning_rate(protocol, epoch):
    return protocol["lr"] * protocol["gamma"] ** sum(epoch >= s for s in protocol["milestones"])


def test_groups(rows):
    return {
        name: [i for i, r in enumerate(rows) if r["split"] in splits]
        for name, splits in [
            ("primary", ("holdout",)),
            ("legacy", ("holdout", "val")),
            ("normal", ("normal",)),
            ("filled", ("filled",)),
        ]
    }


def class_metrics(labels, predictions):
    target = np.asarray(labels, dtype=int)
    pred = np.asarray(predictions, dtype=int)
    require(target.shape == pred.shape and target.ndim == 1 and len(target) > 0, "Incorrect inputs")
    require(((target >= 0) & (target < 4) & (pred >= 0) & (pred < 4)).all(), "Invalid label")
    cm = np.bincount(target * 4 + pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    counts = cm.sum(1)
    recall = tp / counts.clip(min=1)
    f1 = 2 * tp / (counts + cm.sum(0)).clip(min=1)
    return dict(
        n=int(cm.sum()),
        correct=int(tp.sum()),
        accuracy=float(tp.sum() / cm.sum()),
        macro_f1=float(f1.mean()),
        recall=recall.tolist(),
        confusion=cm.tolist(),
    )


def read_rgb(path, expected=None):
    with Image.open(path) as im:
        require(im.size == (256, 256), path)
        x = im.convert("RGB")
    if expected is not None:
        require(fingerprint(x) == expected, path)
    return x


def real_data(pilot):
    manifest = read(pilot / "data/manifest.json")
    expected = {
        f"{label}_{n:03}": ("train" if n <= 6 else "val" if n <= 9 else "holdout")
        for label in CLASSES
        for n in range(1, 19)
    }
    require(
        len(manifest) == 72 and {m["key"]: m["split"] for m in manifest} == expected, "Changed real IDs"
    )
    records = []
    images = []

    def append(key, label, split, rgb):
        records.append(dict(key=key, label=label, split=split, sha=fingerprint(rgb)))
        images.append(np.asarray(rgb))

    for m in manifest:
        key = m["key"]
        d = pilot / "data/pairs" / key
        require(key.startswith(m["label"] + "_"), key)
        target = read_rgb(d / "target.png", m["rgb_sha256"])
        if m["split"] != "train":
            append(key, m["label"], m["split"], target)
    for m in read(pilot / "probe/test_normal.json"):
        require(m["origin"] == "normal/test", m)
        append(
            m["base_id"],
            m["label"],
            "normal",
            read_rgb(pilot / "probe/test_normal" / (m["base_id"] + ".png"), m["base_sha256"]),
        )
    for m in manifest:
        if m["split"] != "holdout":
            continue
        d = pilot / "data/pairs" / m["key"]
        target = read_rgb(d / "target.png", m["rgb_sha256"])
        region = np.asarray(Image.open(d / "mask.png").convert("L")) > 0
        filled = interpolate(target, region)
        require(fingerprint(filled) == fingerprint(read_rgb(d / "proxy.png")), d)
        append(m["key"], m["label"], "filled", filled)
    require(len({m["rgb_sha256"] for m in manifest}) == 72, "Duplicate real image")
    require(len(records) == len({r["sha"] for r in records}) == 120, "Unexpected test set")
    for name, idx in test_groups(records).items():
        require(
            Counter(records[i]["label"] for i in idx)
            == {k: 12 if name == "legacy" else 9 for k in CLASSES},
            name,
        )
    return records, np.stack(images)


def build(full, pilot, out):
    protocol = read(out / "protocol.json")
    require(protocol["classes"] == CLASSES and protocol["input_rows"] == 2000, protocol)
    m = full / "sets/manifest.json"
    verified = read(full / "sets/verified.json")
    require(digest(m) == verified["manifest_sha"] and verified["total"] == 6000, m)
    bank = read(m)
    mode = validate_rotation(bank)
    expected = [f"{label}_{i:03}" for label in CLASSES for i in range(500)]
    require([r["key"] for r in bank] == expected, "Class order or IDs changed")
    rows, test = real_data(pilot)
    exclude = {r["sha"] for r in rows} | {r["rgb_sha256"] for r in read(pilot / "data/manifest.json")}
    dst = out / "inputs"
    if dst.exists():
        raise FileExistsError(dst)
    with tempfile.TemporaryDirectory(dir=out, prefix=".classification-") as temp:
        stage = Path(temp) / "inputs"
        stage.mkdir()
        np.save(stage / "test.npy", test)
        (stage / "test_rows.json").write_text(json.dumps(rows, indent=2))
        summary = {}
        for method in protocol["methods"]:
            clean = method == "base"
            scale = "3" if clean else method[-1]
            kind = "ori" if clean else "image"
            data = np.empty((2000, 256, 256, 3), dtype="uint8")
            seen = {}
            per_class = {name: set() for name in CLASSES}
            for i, r in enumerate(bank):
                label = CLASSES[i // 500]
                require((r["label"], r["number"]) == (label, i % 500), r["key"])
                file = full / "sets" / f"cfg-{scale}" / "fabric" / label / kind / f"{i % 500}.png"
                if clean:
                    sha = r["base_sha"]
                else:
                    rec = r["renders"][scale]
                    require(digest(file) == rec["file_sha"], file)
                    sha = rec["rgb_sha"]
                require(sha not in exclude, "Overlapping pixels")
                previous = seen.setdefault(sha, label)
                # In mixed mode the clean control deliberately gives each
                # base exactly the same exposure under all four target labels.
                require(previous == label or (clean and mode == "mixed"), "Conflicting labels")
                per_class[label].add(sha)
                data[i] = np.asarray(read_rgb(file, sha))
            class_counts = {name: len(v) for name, v in per_class.items()}
            expected_unique = (16 if mode == "mixed" else 4) if clean else 500
            require(all(n == expected_unique for n in class_counts.values()), method)
            np.save(stage / (method + ".npy"), data)
            summary[method] = dict(rows=len(bank), distinct_rgb=len(seen), class_counts=class_counts)
            print(method, summary[method], flush=True)
        files = {f.name: digest(f) for f in stage.iterdir()}
        info = dict(
            bank_sha=digest(m),
            base_mode=mode,
            protocol_sha=digest(out / "protocol.json"),
            methods=summary,
            files=files,
            overlapping_rgb=0,
            test={k: len(v) for k, v in test_groups(rows).items()},
        )
        (stage / "manifest.json").write_text(json.dumps(info, indent=2))
        stage.rename(dst)
    print(info["test"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("full", "pilot", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    build(**vars(ap.parse_args()))
