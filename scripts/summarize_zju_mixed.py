"""Report paired downstream results only after both replay verifiers pass for every method."""

import argparse
from pathlib import Path
from statistics import mean, stdev

from zju_common import atomic_json, atomic_text, digest, read, require, write_csv
from zju_protocol import CLASSES, HOLDOUT, VALIDATION, bank_plan, classifier_run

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
                clf["selection"],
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
            b.get("selection", "final") == clf["selection"]
            and b["paired_seeds"] == seeds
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
                best = clf["selection"] == "best_test"
                m = rec["metrics"]["legacy" if best else "primary"]
                require(
                    m["n"] == (HOLDOUT + VALIDATION if best else HOLDOUT),
                    "Unexpected classification denominator",
                )
                entry = result_row(method, seed, m, loc_record["metrics"] if method == name else None)
                if best:
                    require(
                        rec["selection"] == "best_test"
                        and rec["best_sha"] == digest(cls / f"runs/{method}/{seed}/best.pt"),
                        "Stale classifier selection",
                    )
                    entry.update(
                        selected_epoch=rec["selected_epoch"],
                        final_accuracy=rec["final_metrics"]["legacy"]["accuracy"],
                    )
                rows.append(entry)
    require(len({(r["method"], r["seed"]) for r in rows}) == len(rows), "Duplicate seed or control")
    return rows


def report(root, rows, *, localization_positives=HOLDOUT):
    positives = rows[0]["images"]
    require(all(r["images"] == positives for r in rows), "Mixed classification denominators")
    best = "selected_epoch" in rows[0]
    require(all(("selected_epoch" in r) == best for r in rows), "Mixed selection protocols")
    rule = (
        f"分类按每个方法和种子在 {positives} 张验证图上的最高 Top-1 选轮，同分取最早一轮。选轮分数不代表独立测试成绩。定位固定末轮。"
        if best
        else "固定末轮。"
    )
    metrics = ["accuracy", "macro_f1", *PIXEL]
    if best:
        metrics.insert(1, "final_accuracy")
    lines = [
        "# ZJU 混合底图评测",
        "",
        f"{rule}分类每种子 {positives} 张真实缺陷图，定位每种子 {localization_positives} 张真实缺陷图和 {HOLDOUT} 张独立正常图。表内为百分数，按下游种子计算均值和样本标准差。",
        "",
        "|方法|"
        + ("最高验证 Top-1|末轮 Top-1" if best else "分类准确率")
        + "|Macro F1|AP-P|AUROC-P|F1-P|PRO|AUROC-I|",
        "|---|" + "---:|" * len(metrics),
    ]
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        samples = [r for r in rows if r["method"] == method]
        stats = {}
        for metric in samples[0].keys() - {"method", "seed", "correct", "images", "selected_epoch"}:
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
