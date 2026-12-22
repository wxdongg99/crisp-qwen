"""Manifest checks shared by the conditional sampler and the offline gallery."""

from pathlib import Path

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require
from crisp_qwen.data.zju.cohort_ids import CLASSES


def route_info(folder, label):
    config = read(folder.parent / "config.json")
    receipt = read(folder / "validation.json")
    require(config.get("pattern") == label, f"Wrong target for {folder}")
    require(folder.name == f"step-{receipt['step']:05}", "Wrong checkpoint step")
    require(not config.get("smoke"), "A smoke test is not a trained checkpoint")
    if config.get("storage") == "compact":
        require(
            receipt["run_id"] == config["run_id"] and receipt["pattern"] == label,
            "Checkpoint and class metadata disagree",
        )
    return config, dict(
        checkpoint=str(folder),
        step=receipt["step"],
        weight_sha=receipt["adapter_sha"],
        config_sha=digest(folder.parent / "config.json"),
    )


def resolve_routes(root, step=None):
    configs, routes = {}, {}
    for label in CLASSES:
        folder = root / label
        tag = f"step-{step:05}" if step is not None else (folder / "latest").read_text().strip()
        require(Path(tag).name == tag and tag.startswith("step-"), "Invalid checkpoint pointer")
        configs[label], routes[label] = route_info(folder / tag, label)
    first = configs[CLASSES[0]]
    for key in (
        "tune",
        "blocks",
        "rank",
        "alpha",
        "objective",
        "optimizer",
        "lr",
        "seed",
        "model",
        "prompt",
        "initial",
        "spatial",
        "views_sha",
        "cache_sha",
        "vae",
        "storage",
    ):
        require(all(c.get(key) == first.get(key) for c in configs.values()), f"Incompatible {key}")
    require(len({r["step"] for r in routes.values()}) == 1, "Specify a common --pattern-step")
    return first, routes
