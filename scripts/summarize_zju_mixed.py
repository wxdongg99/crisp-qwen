"""Report paired downstream results only after both replay verifiers pass for every method."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from zju_common import atomic_json, atomic_text, digest, read, require, write_csv
from zju_protocol import CLASSES, HOLDOUT, bank_plan, classifier_run

PIXEL = ("ap_p", "auroc_p", "f1_p", "pro", "auroc_i")


def paired(seen, task, seed, fields):
    require(seen.setdefault((task, seed), fields) == fields, f"Incompatible {task} runs at seed {seed}")


def result_row(method, seed, m, measures=None):
    row = dict(
        method=method,
        seed=seed,
        correct=m["correct"],
        images=m["n"],
        accuracy=m["accuracy"],
        macro_f1=m["macro_f1"],
    )
    row.update({f"recall_{label}": v for label, v in zip(CLASSES, m["recall"])})
    if measures is not None:
        row.update({k: measures[k] for k in PIXEL})
        row.update({f"ap_{label}": measures["class_ap"][label] for label in CLASSES})
    return row


def collect(root, names):
    bank = read(root / "checks/bank.json")
    require(digest(root / "data/manifest.json") == bank["manifest_sha"], "Changed Q95 manifest")
    signatures = {}
    rows = []
    for name in names:
        check = read(root / f"checks/{name}.json")
        index = root / "sets" / name / "manifest.json"
        require(
            check["paired_sha"] == bank["paired_sha"]
            and check["manifest_sha"] == bank["manifest_sha"]
            and check["set_sha"] == digest(index)
            and check["pixel_differences"] == 0,
            name,
        )
        run = root / "eval" / name
        detector = run / "loc"
        cls = run / "cls"
        loc = bank_plan(detector / "protocol.json")
        clf = classifier_run(cls)
        seeds = loc["seeds"]
        require(seeds == clf["seeds"] and len(seeds) > 1, "Unpaired seeds")
        require(
            clf["set_manifest_sha"] == check["set_sha"] == loc["set_manifest_sha"],
            "Stale downstream inputs",
        )
        paired(
            signatures,
            "cohort",
            None,
            (
                seeds,
                loc["epochs"],
                clf["epochs"],
                digest(cls / "inputs/test.npy"),
                digest(cls / "inputs/test_rows.json"),
            ),
        )
        a, b = read(detector / "verified.json"), read(cls / "verified.json")
        require(
            a["runs"] == len(seeds)
            and a["test"] == 2 * HOLDOUT
            and a["max_prediction_delta"] is not None
            and a["test_intersections"] == 0,
            "Localization replay missing",
        )
        require(
            b["paired_seeds"] == seeds
            and b["gpu_label_differences"] == 0
            and b["runs"] == len(clf["methods"]) * len(seeds),
            "Classifier replay missing",
        )
        for seed in seeds:
            loc_record = read(detector / f"localization/{name}/{seed}/result.json")
            paired(
                signatures,
                "localization",
                seed,
                [
                    loc_record[k]
                    for k in ("full_init", "pair_sha", "gt_sha", "test_sha", "schedule_sha", "steps")
                ],
            )
            for method in clf["methods"]:
                require(method in (name, "base"), "Unexpected classifier")
                rec = read(cls / f"runs/{method}/{seed}/result.json")
                paired(signatures, "classification", seed, [rec[k] for k in ("init", "schedule")])
                m = rec["metrics"]["primary"]
                require(m["n"] == HOLDOUT, "Unexpected classification denominator")
                rows.append(
                    result_row(method, seed, m, loc_record["metrics"] if method == name else None)
                )
    require(len({(r["method"], r["seed"]) for r in rows}) == len(rows), "Duplicate seed or control")
    return rows


def report(root, rows):
    positives = rows[0]["images"]
    require(all(r["images"] == positives for r in rows), "Mixed classification denominators")
    metrics = ["accuracy", "macro_f1", *PIXEL]
    lines = [
        "# ZJU 混合底图评测",
        "",
        f"固定末轮。分类每种子 {positives} 张真实缺陷图，定位每种子 {positives} 张真实缺陷图和 {HOLDOUT} 张独立正常图。表内为百分数，按下游种子计算均值和样本标准差。",
        "",
        "|方法|分类准确率|Macro F1|AP-P|AUROC-P|F1-P|PRO|AUROC-I|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        samples = [r for r in rows if r["method"] == method]
        stats = {}
        for metric in samples[0].keys() - {"method", "seed", "correct", "images"}:
            values = [r[metric] for r in samples]
            stats[metric] = dict(mean=mean(values), sample_sd=stdev(values), seeds=len(values))
        summary[method] = stats
        text = [
            f"{stats[k]['mean'] * 100:.2f} ± {stats[k]['sample_sd'] * 100:.2f}" if k in stats else "—"
            for k in metrics
        ]
        lines.append("|" + "|".join([method, *text]) + "|")
    lines.extend(
        ["", "base 是单独的未编辑底图分类对照。每种方法只生成一套图像，三个种子用于训练下游模型。", ""]
    )
    keys = dict.fromkeys(k for row in rows for k in row)
    write_csv(root / "paired_seeds.csv", [{**keys, **r} for r in rows])
    atomic_json(root / "paired_summary.json", summary)
    atomic_text(root / "REPORT.md", "\n".join(lines))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=["ldm", "lora", "patterns"])
    args = p.parse_args()
    report(args.root, collect(args.root, args.methods))
