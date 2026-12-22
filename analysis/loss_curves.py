"""Check paired independent LoRA losses and publish a self-contained interactive chart."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from crisp_qwen.core.io import atomic_json, atomic_text, read, require, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.data.spec import SPLITS

METRICS = ("global", "foreground", "background")
PROBABILITIES = (80, 100)
WINDOW = 100


def validation(result, pattern, indices):
    rows = result["records"]
    expected = [(f"{pattern}_{i:03}", j) for i in SPLITS["val"] for j in indices]
    require([(r["key"], r["index"]) for r in rows] == expected, "Changed validation split or noise index")
    stats = {}
    for key in METRICS:
        value = mean(r[key] for r in rows)
        require(
            math.isfinite(value) and math.isclose(value, result["mean"][key], abs_tol=1e-10),
            f"Bad validation average for {pattern}/{key}",
        )
        stats[key] = value
    return stats


def average(rows):
    return {k: mean(r[k] for r in rows) for k in METRICS}


def train_blocks(rows, window=WINDOW):
    require(
        len(rows) % window == 0 and all(r["step"] == j + 1 for j, r in enumerate(rows)),
        "Training record missing or repeated",
    )
    return {j: average(rows[j - window : j]) for j in range(window, len(rows) + 1, window)}


def paired_table(data, kind):
    steps = list(next(iter(data.values())))
    require(all(list(s) == steps for s in data.values()), "Incomplete comparison")
    rows = []
    for j in steps:
        for pc in PROBABILITIES:
            group = [data[pc, p][j] for p in CLASSES]
            for pattern, stats in zip(["all", *CLASSES], [average(group), *group]):
                require(all(math.isfinite(v) for v in stats.values()), "Nonfinite score")
                rows.append(dict(split=kind, step=j, probability=pc, pattern=pattern, **stats))
    return rows


def chart_data(start, extension=None):
    scores, training = {}, {}
    replay = {}
    if extension:
        report = read(extension / "checks/replay.json")
        replay = {(r["probability"], r["pattern"], r["step"]): r for r in report["results"]}
        require(
            len(replay) == report["total"] == len(report["results"]), "Incomplete common-device replay"
        )
    seen = set()
    indices = None
    shared = None
    for pc in PROBABILITIES:
        for pattern in CLASSES:
            key = pc, pattern
            path = start / f"prob{pc}/train" / pattern
            cfg = read(path / "config.json")
            require(
                cfg["pattern"] == pattern
                and cfg["augment_probability"] == pc / 100
                and cfg["tune"] == "lora"
                and cfg["augmentation"] == "crisp-v2"
                and cfg["objective"] == "global",
                "Wrong independent LoRA run",
            )
            indices = indices or cfg["validation_indices"]
            fingerprint = tuple(
                cfg[k] for k in ("cache_sha", "views_sha", "seed", "steps", "initial", "lr", "optimizer")
            )
            shared = shared or fingerprint
            require(
                cfg["validation_indices"] == indices and len(indices) == 4 and fingerprint == shared,
                "Unpaired reference",
            )
            scores[key] = {0: validation(read(path / "base.json"), pattern, indices)}
            end = path / f"step-{cfg['steps']:05}"
            folders = sorted(path.glob("step-[0-9]*"))
            if extension:
                require(
                    digest(end / "train.jsonl")
                    == digest(extension / f"parent{pc}" / pattern / end.name / "train.jsonl"),
                    "Wrong parent history",
                )
                dest = extension / "runs" / pattern / f"aug{pc}"
                new = read(dest / "config.json")
                require(
                    new["parent"]["parent_config_sha"] == digest(path / "config.json")
                    and new["validation_indices"] == indices,
                    "Parent or validation protocol changed",
                )
                folders += sorted(dest.glob("step-[0-9]*"))
                end = dest / f"step-{new['steps']:05}"
            for d in folders:
                rec = read(d / "validation.json")
                step = rec["step"]
                require(step not in scores[key] and d.name == f"step-{step:05}", "Invalid step folder")
                original = rec["metrics"]
                result = original
                if extension and step >= cfg["steps"]:
                    k = pc, pattern, step
                    check = replay[k]
                    seen.add(k)
                    require(
                        check["original"] == original["mean"]
                        and check["state_sha"] == rec["state_sha"]
                        and check["history_sha"] == digest(d / "train.jsonl"),
                        "Changed replay source",
                    )
                    result = check["metrics"]
                scores[key][step] = validation(result, pattern, indices)
            require(max(scores[key]) == int(end.name[5:]), "Missing final validation")
            history = [json.loads(line) for line in (end / "train.jsonl").read_text().splitlines()]
            require(len(history) == max(scores[key]), "Incomplete history")
            training[key] = train_blocks(history)
    require(set(replay) == seen, "Unused replay scores")
    return paired_table(scores, "validation") + paired_table(training, "training")


def panel(rows, *, comparison="probability"):
    payload = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = Path(__file__).with_name("loss_panel.html").read_text()
    require(comparison in ("probability", "method", "routed"), "Unsupported comparison")
    return (
        template.replace("__LOSS_DATA__", payload)
        .replace("__WINDOW__", str(WINDOW))
        .replace("__SERIES__", comparison)
    )


def attach(page, fragment, *, first=False):
    require('id="zju-loss"' not in page and page.count("</main>") == 1, "Use the original gallery once")
    if first:
        page = page.replace("<title>", "<title>验证与训练曲线 · ", 1)
        page = page.replace("同一底图上的缺陷生成对照", "同一底图上的缺陷生成对照 · 历史样本", 1)
        marker = "<header>"
        require(page.count(marker) == 1, "No gallery header")
        return page.replace(marker, fragment + marker)
    return page.replace("</main>", fragment + "</main>").replace(
        "<nav>", '<nav><a href="#zju-loss">新版 LoRA 损失曲线 ↓</a>', 1
    )


def standalone(fragment):
    return (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZJU LoRA · 训练与验证损失</title>
<style>body{margin:0;background:#f1f4f5;color:#172a36;font:15px/1.6 system-ui,sans-serif}
main{max-width:1130px;margin:auto;padding:clamp(8px,3vw,28px)}</style>
<main>"""
        + fragment
        + "</main></html>"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--extension", type=Path)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument(
        "--gallery", type=Path, help="Existing HTML with image paths relative to the destination"
    )
    a = cli.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    rows = chart_data(a.reference, a.extension)
    html = panel(rows)
    atomic_json(a.dest / "loss.json", rows)
    write_csv(a.dest / "loss.csv", rows)
    atomic_text(a.dest / "LOSS.html", standalone(html))
    if a.gallery:
        require(
            a.gallery.resolve() != (a.dest / "GALLERY.html").resolve(),
            "Keep the unmodified gallery source",
        )
        atomic_text(a.dest / "GALLERY.html", attach(a.gallery.read_text(), html, first=True))


if __name__ == "__main__":
    main()
