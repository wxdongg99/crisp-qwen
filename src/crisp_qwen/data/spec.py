"""Dataset profiles and ordered train/validation identities. No model or GPU imports."""

import re
from string import Formatter
from dataclasses import dataclass
from pathlib import Path

from crisp_qwen.core.io import ROOT, read, require

PROFILES = ROOT / "configs/datasets"

KEYS = {
    *("name", "layout", "root_env", "masks_env", "labels", "category", "splits", "size"),
    *("mask_suffix", "normals_per_label"),
    *("resize", "background", "prompt", "min_mask_area", "mask_directories"),
    *("folders", "label_names"),
    "generator",
    "evaluator",
    "executor",
    "mask_source",
}


def component(name):
    require(
        isinstance(name, str) and re.fullmatch(r"[\w][\w. -]*", name) and name.strip() == name,
        f"Expected a single dataset path component, got {name!r}",
    )
    return name


FOLDERS = dict(normal="train/good", test_normal="test/good", defects="test", truth="ground_truth")


def template(text, fields):
    require(isinstance(text, str) and text.strip(), "Expected a non-empty template")
    for _, key, fmt, conv in Formatter().parse(text):
        require(key is None or key in fields and not fmt and not conv, f"Invalid template field: {key}")
    return text.format(**fields)


def product_policy(spec):
    from crisp_qwen.data.masks.policy import minimum

    require(
        spec.get("background") == "category" and spec.get("resize") in ("stretch", "pad"),
        "Invalid dataset policies",
    )
    require(
        isinstance(spec.get("mask_suffix"), str) and re.fullmatch(r"[\w-]*", spec["mask_suffix"]),
        "Invalid GT suffix",
    )
    splits = spec["splits"]
    require(
        isinstance(splits, dict)
        and set(splits) == {"train_divisor", "validation_limit"}
        and all(type(v) is int and v > 0 for v in splits.values())
        and splits["train_divisor"] > 1,
        "Invalid split",
    )
    minimum(spec.get("min_mask_area", 1))
    paths = spec.get("folders", {})
    require(isinstance(paths, dict) and paths.keys() <= FOLDERS.keys(), "Unknown folders key")
    for name, path in paths.items():
        require(
            isinstance(path, str) and all(component(x) for x in path.split("/")),
            f"Invalid folders.{name}",
        )
    require(len(set({**FOLDERS, **paths}.values())) == 4, "Dataset folders must be distinct")
    label_names = spec.get("label_names", {})
    require(
        isinstance(label_names, dict)
        and all(component(k) and isinstance(v, str) and v.strip() for k, v in label_names.items()),
        "Invalid label_names",
    )
    if spec["labels"] != "discover":
        require(label_names.keys() <= set(spec["labels"]), "Unknown label_names key")
    if "mask_directories" in spec:
        names = spec["mask_directories"]
        require(
            isinstance(names, list)
            and names
            and all(component(template(v, dict(category="product"))) for v in names),
            "Invalid mask_directories",
        )


def profile(name):
    path = Path(name)
    if path.suffix == ".json" and (ROOT / "profile.json").is_file():
        path = ROOT / "profile.json"
    spec = read(path if path.suffix == ".json" else PROFILES / (component(name) + ".json"))
    require(isinstance(spec, dict), "Expected a dataset profile object")
    unknown = spec.keys() - KEYS
    require(not unknown, f"Unknown profile keys: {sorted(unknown)}")
    missing = {
        "name",
        "layout",
        "root_env",
        "masks_env",
        "size",
        "labels",
        "splits",
        "prompt",
    } - spec.keys()
    require(not missing, f"Missing profile keys: {sorted(missing)}")
    for k in ("name", "layout", "generator", "evaluator", "executor", "mask_source", "category"):
        if k in spec:
            component(spec[k])
    for key in ("root_env", "masks_env"):
        require(isinstance(spec[key], str) and re.fullmatch(r"[A-Za-z_]\w*", spec[key]), f"Invalid {key}")
    require(spec["size"] == 256, "The Qwen edit model currently requires a 256 x 256 canvas")
    labels = spec["labels"]
    require(
        labels == "discover"
        or isinstance(labels, list)
        and labels
        and len(set(map(component, labels))) == len(labels),
        "Invalid labels",
    )
    template(spec["prompt"], dict(label="defect", category="product"))
    if spec["layout"] == "zju":
        require(
            spec == read(PROFILES / "zju.json"),
            "Use the frozen ZJU protocol or an AnomalyDiffusion profile",
        )
    else:
        require("normals_per_label" not in spec, "normals_per_label only applies to ZJU")
        product_policy(spec)
    return spec


ZJU = profile("zju")
SPLITS = {k: range(start, end + 1) for k, (start, end) in ZJU["splits"].items()}
REAL_IDS = {
    f"{label}_{i:03}": split for label in ZJU["labels"] for split, ids in SPLITS.items() for i in ids
}


@dataclass(frozen=True)
class Panel:
    train: tuple
    val: tuple
    per_label: int

    def visits(self, steps):
        """Complete each mixed source cycle before slicing independent ZJU jobs."""
        return ((steps + self.per_label - 1) // self.per_label) * len(self.train)


ZJU_PANEL = Panel(
    *(tuple(k for k, s in REAL_IDS.items() if s == group) for group in ("train", "val")),
    len(SPLITS["train"]),
)


def panel_for(meta):
    """Old caches are always ZJU. A new single-defect cache carries its explicit source IDs."""
    if "unit" not in meta:
        return ZJU_PANEL
    unit = meta["unit"]
    component(unit["category"])
    label = component(unit["label"])
    a, b, c = (tuple(unit[k]) for k in ("train", "val", "holdout"))
    keys = a + b + c
    require(
        a
        and b
        and len(set(keys)) == len(keys)
        and all(component(k).startswith(label + "_") for k in keys),
        "Invalid defect split or duplicate keys",
    )
    return Panel(a, b, len(a))
