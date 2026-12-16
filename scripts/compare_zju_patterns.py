"""Compare four independent ZJU tails to one shared run at equal total update count."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from zju_common import read, require, write_csv
from zju_compact import DELTA
from zju_pattern import matches
from zju_protocol import CLASSES, SPLITS
from zju_routes import resolve_routes
from zju_tail import WEIGHTS

FIELDS = ("global", "foreground", "background")


def slots(metrics, pattern):
    rows = [r for r in metrics["records"] if matches(r, pattern)]
    result = {(r["key"], r["index"]): r for r in rows}
    require(len(result) == len(rows) > 0, "Missing or duplicate validation draws")
    return result


def history(path):
    return [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]


def compare(root, shared, step):
    _, routes = resolve_routes(root, step)
    shared_step = read(shared / "validation.json")["step"]
    control = read(shared.parent / "config.json")
    require(
        not control.get("pattern") and shared_step == sum(r["step"] for r in routes.values()),
        "Choose the shared checkpoint at the same total optimization budget",
    )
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
            "cache_sha",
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
        counts["inference"] += (path / DELTA).stat().st_size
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
    counts["all_exports"] = sum((d / DELTA).stat().st_size for d in checkpoints)
    counts["resume"] = sum(
        (d / "resume.pt").stat().st_size for d in checkpoints if (d / "resume.pt").exists()
    )
    counts["old_full_per_step"] = sum((shared / k).stat().st_size for k in (WEIGHTS, "state.pt"))
    counts["old_full_for_same_snapshots"] = counts["old_full_per_step"] * len(checkpoints)
    counts["retained"] = counts["all_exports"] + counts["resume"]
    report = dict(
        shared_step=shared_step,
        paired_updates=len(observed.intersection(range(1, shared_step + 1))),
        checkpoints=len(checkpoints),
        bytes=counts,
        results=results,
    )
    target = root / f"paired-{shared_step}"
    target.with_suffix(".json").write_text(json.dumps(report, indent=2))
    write_csv(target.with_suffix(".csv"), results)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shared", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    compare(**vars(p.parse_args()))
