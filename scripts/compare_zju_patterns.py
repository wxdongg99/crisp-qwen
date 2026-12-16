"""Compare four independent ZJU adapters to one shared run at equal total update count."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from zju_common import atomic_json, digest, read, require, write_csv
from zju_pattern import matches
from zju_protocol import CLASSES, SPLITS
from zju_routes import resolve_routes

FIELDS = ("global", "foreground", "background")


def slots(metrics, pattern):
    rows = [r for r in metrics["records"] if matches(r, pattern)]
    result = {(r["key"], r["index"]): r for r in rows}
    require(len(result) == len(rows) > 0, "Missing or duplicate validation draws")
    return result


def history(path):
    return [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]


def check_cache_pair(first, second, first_sha, second_sha):
    """Allow a VAE metadata change only if every cached input and its provenance agree."""
    require(digest(first) == first_sha and digest(second) == second_sha, "Feature cache changed")
    if first_sha == second_sha:
        return "same_digest"
    import torch
    from safetensors import safe_open

    with safe_open(first, framework="pt") as a, safe_open(second, framework="pt") as b:
        meta_a, meta_b = a.metadata() or {}, b.metadata() or {}
        meta_a.pop("vae", None)
        meta_b.pop("vae", None)
        require(
            meta_a == meta_b and set(a.keys()) == set(b.keys()), "Incompatible cache metadata or keys"
        )
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            require(x.dtype == y.dtype and torch.equal(x, y), f"Different cached tensor {key}")
    return "identical_tensors"


def compare(root, shared, step):
    from zju_adapters import storage

    first, routes = resolve_routes(root, step)
    shared_receipt = read(shared / "validation.json")
    shared_step = shared_receipt["step"]
    control = read(shared.parent / "config.json")
    require(
        not control.get("pattern") and shared_step == sum(r["step"] for r in routes.values()),
        "Choose the shared checkpoint at the same total optimization budget",
    )
    require(first.get("tune", "lora") == control.get("tune", "lora"), "Different adapter types")
    cache_check = check_cache_pair(
        root / "features.safetensors",
        shared.parent.parent / "features.safetensors",
        first["cache_sha"],
        control["cache_sha"],
    )
    export = storage(first).filename
    shared_export = storage(control).filename
    require(digest(shared / shared_export) == shared_receipt["adapter_sha"], "Changed shared weights")
    records = history(shared)
    require(len(records) == shared_step, "Incomplete shared log")
    merged = read(shared / "validation.json")["metrics"]
    base = read(shared.parent / "base.json")
    results = []
    observed = set()
    counts = Counter()
    for pattern, route in routes.items():
        path = Path(route["checkpoint"])
        cfg = read(path.parent / "config.json")
        for k in (
            "initial",
            "model",
            "blocks",
            "rank",
            "alpha",
            "views_sha",
            "validation_indices",
            "seed",
            "optimizer",
            "lr",
            "wd",
            "prompt",
            "text_noise",
            "projection_lr",
            "spatial",
            "objective",
        ):
            require(cfg.get(k) == control.get(k), f"Different {k} for {pattern}")
        require(
            slots(base, pattern) == slots(read(path.parent / "base.json"), pattern),
            "Initial prediction differs",
        )
        history_rows = history(path)
        require(len(history_rows) == route["step"], path)
        for row in history_rows:
            source = row["source_step"]
            require(
                matches(row, pattern) and source > 0 and source not in observed,
                "Invalid training assignment",
            )
            observed.add(source)
            if source <= len(records):
                ref = records[source - 1]
                require(all(row[k] == ref[k] for k in ("key", "view", "index")), "Mismatched source draw")
        trained = read(path / "validation.json")["metrics"]
        a, b = slots(merged, pattern), slots(trained, pattern)
        require(
            a.keys() == b.keys()
            and len(b) == len(trained["records"]) == len(SPLITS["val"]) * len(cfg["validation_indices"]),
            "Wrong validation cohort",
        )
        for method, panel in (("shared", a), ("independent", b)):
            results.append(
                dict(
                    pattern=pattern,
                    method=method,
                    draws=len(panel),
                    **{k: mean(r[k] for r in panel.values()) for k in FIELDS},
                )
            )
        require(digest(path / export) == route["weight_sha"], f"Changed export for {pattern}")
        counts["inference"] += (path / export).stat().st_size
    for method in ("shared", "independent"):
        subset = [r for r in results if r["method"] == method]
        results.append(
            dict(
                pattern="all",
                method=method,
                draws=sum(r["draws"] for r in subset),
                **{k: mean(r[k] for r in subset) for k in FIELDS},
            )
        )
    checkpoints = [d for label in CLASSES for d in (root / label).glob("step-*") if d.is_dir()]
    counts["all_exports"] = sum((d / export).stat().st_size for d in checkpoints)
    counts["resume"] = sum(
        f.stat().st_size for d in checkpoints for f in (d / "resume.pt", d / "state.pt") if f.is_file()
    )
    counts["old_full_per_step"] = sum((shared / k).stat().st_size for k in (shared_export, "state.pt"))
    counts["old_full_for_same_snapshots"] = counts["old_full_per_step"] * len(checkpoints)
    counts["retained"] = counts["all_exports"] + counts["resume"]
    report = dict(
        shared_step=shared_step,
        cache_check=cache_check,
        paired_updates=len(observed.intersection(range(1, shared_step + 1))),
        checkpoints=len(checkpoints),
        bytes=counts,
        results=results,
    )
    target = root / f"paired-{shared_step}"
    atomic_json(target.with_suffix(".json"), report)
    write_csv(target.with_suffix(".csv"), results)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    compare(**vars(p.parse_args()))
