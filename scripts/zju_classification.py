"""Prepare and audit the four-pattern ZJU classifier inputs for the full CFG sweep."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from zju_cls_data import class_metrics as class_metrics
from zju_cls_data import class_order as class_order
from zju_cls_data import method_scale, read_rgb, real_data, test_groups
from zju_common import digest, read, require
from zju_maskbank import validate_rotation
from zju_protocol import CLASSES, CONFIGS, NORMAL_POOL, NORMALS_PER_PATTERN, classification_plan
from zju_protocol import learning_rate as learning_rate

__all__ = ["build", "class_order", "class_metrics", "test_groups", "learning_rate", "real_data"]


def build(full, pilot, out):
    m = full / "sets/manifest.json"
    verified = read(full / "sets/verified.json")
    require(digest(m) == verified["manifest_sha"], m)
    bank = read(m)
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if not protocol_path.exists():
        shutil.copyfile(CONFIGS / "zju_classification.json", protocol_path)
    protocol = classification_plan(read(protocol_path), len(bank))
    per = protocol["ids_per_pattern"]
    renders = bank[0]["renders"]
    require(
        renders
        and verified["conditions"] == len(bank)
        and verified["total"] == len(bank) * len(renders)
        and all(r["renders"].keys() == renders.keys() for r in bank),
        "Incomplete render bank",
    )
    mode = validate_rotation(bank, per)
    expected = [f"{label}_{i:03}" for label in CLASSES for i in range(per)]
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
            scale = method_scale(method, renders)
            kind = "ori" if clean else "image"
            data = np.empty((len(bank), 256, 256, 3), dtype="uint8")
            seen = {}
            per_class = {name: set() for name in CLASSES}
            for i, r in enumerate(bank):
                label = CLASSES[i // per]
                require((r["label"], r["number"]) == (label, i % per), r["key"])
                file = full / "sets" / f"cfg-{scale}" / "fabric" / label / kind / f"{i % per}.png"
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
            expected_unique = (
                min(per, NORMAL_POOL if mode == "mixed" else NORMALS_PER_PATTERN) if clean else per
            )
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
