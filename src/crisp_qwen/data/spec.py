"""Dataset profiles and ordered train/validation identities. No model or GPU imports."""

import re
from dataclasses import dataclass
from pathlib import Path

from crisp_qwen.core.io import ROOT, read, require

PROFILES = ROOT / "configs/datasets"

KEYS = {
    *("name", "layout", "root_env", "masks_env", "labels", "category", "splits", "size"),
    *("mask_suffix", "normals_per_label"),
    *("resize", "background", "prompt", "min_mask_area", "mask_directories"),
}


def component(name):
    require(
        isinstance(name, str) and re.fullmatch(r"[\w][\w. -]*", name) and name.strip() == name,
        f"Expected a single dataset path component, got {name!r}",
    )
    return name


def profile(name):
    path = Path(name)
    if path.suffix == ".json" and (ROOT / "profile.json").is_file():
        path = ROOT / "profile.json"
    spec = read(path if path.suffix == ".json" else PROFILES / (component(name) + ".json"))
    component(spec["name"])
    unknown = spec.keys() - KEYS
    require(not unknown, f"Unknown profile keys: {sorted(unknown)}")
    require(spec["size"] == 256, "The Qwen edit model currently requires a 256 x 256 canvas")
    labels = spec["labels"]
    if labels != "discover":
        require(
            isinstance(labels, list) and labels and len(set(map(component, labels))) == len(labels),
            "Invalid labels",
        )
    if spec["layout"] == "zju":
        require(
            spec == read(PROFILES / "zju.json"),
            "Use the frozen ZJU protocol or an AnomalyDiffusion profile",
        )
    elif component(spec["layout"]) == "anomalydiffusion":
        require(
            spec["background"] == "category" and spec["resize"] in ("stretch", "pad"),
            "Invalid dataset policies",
        )
        require(re.fullmatch(r"[\w-]*", spec["mask_suffix"]) is not None, "Invalid GT suffix")
        require(
            all(
                type(spec["splits"][k]) is int and spec["splits"][k] > 0
                for k in ("train_divisor", "validation_limit")
            )
            and spec["splits"]["train_divisor"] > 1,
            "Invalid split",
        )
    require(spec["prompt"].format(label="defect", category="product").strip(), "Empty edit prompt")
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
