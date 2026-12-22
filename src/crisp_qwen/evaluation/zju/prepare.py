"""Prepare and audit the four-pattern ZJU classifier inputs for the full CFG sweep."""

import argparse
import json
from pathlib import Path

import numpy as np

from crisp_qwen.evaluation.zju.panels import class_metrics as class_metrics
from crisp_qwen.evaluation.zju.panels import class_order as class_order
from crisp_qwen.evaluation.zju.panels import method_scale, read_rgb, real_data, test_groups
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest
from crisp_qwen.data.zju.cohort_ids import CLASSES, NORMAL_POOL, NORMALS_PER_PATTERN
from crisp_qwen.data.zju.protocol import (
    CLASSIFIER_SELECTIONS,
    classification_plan,
    classification_selection,
)
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.data.zju.protocol import learning_rate as learning_rate
from crisp_qwen.data.zju.sets import GeneratedSet, fabric

__all__ = ["build", "class_order", "class_metrics", "test_groups", "learning_rate", "real_data"]


def prepare_protocol(data_set, out, template, selection=None, include_base=None):
    """Freeze the resolved methods once. Never change a bound protocol on retry."""
    path = out / "protocol.json"
    if not path.exists():
        raw = read(template)
        if selection is not None and selection != classification_selection(raw):
            raw.update(selection=selection)
            raw.pop("primary", None)
            raw.pop("secondary", None)
        if data_set.name:
            raw.update(set_name=data_set.name, set_manifest_sha=data_set.sha)
            methods = [data_set.name]
        else:
            methods = [m for m in raw["methods"] if m != "base"]
        if include_base is None:
            include_base = raw.get("include_base", data_set.name is not None or "base" in raw["methods"])
        raw.update(include_base=include_base, methods=methods + (["base"] if include_base else []))
        classification_plan(raw, len(data_set.rows))
        atomic_json(path, raw)
    protocol = classification_plan(read(path), len(data_set.rows))
    require(
        (selection is None or selection == protocol["selection"])
        and (include_base is None or include_base == ("base" in protocol["methods"])),
        "Cannot change a frozen classification protocol",
    )
    if data_set.name:
        require(protocol.get("set_manifest_sha") == data_set.sha, "Different classifier set")
    return protocol


def build(
    full,
    pilot,
    out,
    source=None,
    template=CONFIGS / "zju_classification.json",
    selection=None,
    include_base=None,
):
    data_set = GeneratedSet(source if source else full / "sets")
    bank, per, mode = data_set.rows, data_set.per, data_set.mode
    renders = bank[0]["renders"]
    out.mkdir(parents=True, exist_ok=True)
    protocol = prepare_protocol(data_set, out, template, selection, include_base)
    rows, test = real_data(pilot)
    exclude = {r["sha"] for r in rows} | {r["rgb_sha256"] for r in read(pilot / "data/manifest.json")}
    dst = out / "inputs"
    with staged_dir(dst) as stage:
        np.save(stage / "test.npy", test)
        (stage / "test_rows.json").write_text(json.dumps(rows, indent=2))
        summary = {}
        for method in protocol["methods"]:
            clean = method == "base"
            scale = method_scale(method, renders)
            kind = "ori" if clean else "image"
            data = np.empty((len(bank), SIZE, SIZE, 3), dtype="uint8")
            seen = {}
            per_class = {name: set() for name in CLASSES}
            for i, r in enumerate(bank):
                label = CLASSES[i // per]
                require((r["label"], r["number"]) == (label, i % per), r["key"])
                file = fabric(data_set.path, r, scale) / kind / f"{i % per}.png"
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
            bank_sha=data_set.sha,
            base_mode=mode,
            protocol_sha=digest(out / "protocol.json"),
            methods=summary,
            files=files,
            overlapping_rgb=0,
            test={k: len(v) for k, v in test_groups(rows).items()},
        )
        if source:
            info["set_dir"] = str(data_set.path.resolve())
        (stage / "manifest.json").write_text(json.dumps(info, indent=2))
    print(info["test"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--full", type=Path)
    src.add_argument("--set", type=Path, dest="source")
    for key in ("pilot", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--protocol", dest="template", type=Path, default=CONFIGS / "zju_classification.json")
    ap.add_argument(
        "--selection",
        choices=CLASSIFIER_SELECTIONS,
        help="Override the template for a fresh run. best_test selects the highest Top-1 on 007..018, keeping the first tie.",
    )
    base = ap.add_mutually_exclusive_group()
    base.add_argument(
        "--include-base",
        dest="include_base",
        action="store_true",
        help="Add the unedited control when preparing a new evaluation.",
    )
    base.add_argument(
        "--no-base",
        dest="include_base",
        action="store_false",
        help="Skip the control when another method already supplies it.",
    )
    ap.set_defaults(include_base=None)
    build(**vars(ap.parse_args()))
