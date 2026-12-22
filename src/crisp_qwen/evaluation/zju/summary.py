"""Report paired downstream results only after both replay verifiers pass for every method."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from crisp_qwen.evaluation.zju.panels import final_results
from crisp_qwen.core.io import atomic_json, atomic_text, read, require, write_csv
from crisp_qwen.core.hashing import digest
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT, VALIDATION
from crisp_qwen.data.zju.protocol import PRIMARY_LOCALIZATION, SMALL_AREA, bank_plan, classifier_run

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
        ap = measures["class_ap"]
        require(set(ap) == set(CLASSES), "Missing pattern AP")
        row["macro_ap"] = mean(ap.values())
        for key in ("small_ap", "large_ap"):
            if measures[key] is not None:
                row[key] = measures[key]
        row.update({k: measures[k] for k in PIXEL})
        row.update({f"ap_{label}": ap[label] for label in CLASSES})
    return row


def area_records(detector, proof, method, seeds):
    """Older verified runs kept area AP only in the verifier's per-seed CSV."""
    path = detector / "localization.csv"
    if "localization_sha" in proof:
        require(proof["area_threshold"] == SMALL_AREA, "Different area threshold")
        require(digest(path) == proof["localization_sha"], "Changed localization table")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == len(seeds)
        and {int(r["seed"]) for r in rows} == set(seeds)
        and all(r["cfg"] == method for r in rows),
        "Wrong localization seeds or method",
    )
    return {int(r["seed"]): r for r in rows}


def checked_areas(row, metrics):
    for key, value in {**metrics["class_ap"], **{k: metrics[k] for k in PIXEL}}.items():
        require(math.isclose(float(row[key]), value, abs_tol=1e-10), "Stale localization table")
    areas = {k: float(row[k]) if row[k] else None for k in ("small_ap", "large_ap")}
    require(all(v is None or 0 <= v <= 1 for v in areas.values()), "Invalid area AP")
    return dict(metrics, **areas)


def verified_inputs(root, name, bank, signatures):
    run = root / "eval" / name
    check = read(root / f"checks/{name}.json")
    index = root / "sets" / name / "manifest.json"
    require(
        check["paired_sha"] == bank["paired_sha"]
        and check["manifest_sha"] == bank["manifest_sha"]
        and check["set_sha"] == digest(index)
        and check["pixel_differences"] == 0,
        name,
    )
    detector, cls = run / "loc", run / "cls"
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
    loc_proof, cls_proof = read(detector / "verified.json"), read(cls / "verified.json")
    require(
        loc_proof["runs"] == len(seeds)
        and loc_proof["test"] == 2 * HOLDOUT
        and loc_proof["max_prediction_delta"] is not None
        and loc_proof["test_intersections"] == 0,
        "Localization replay missing",
    )
    require(
        cls_proof.get("selection", "final") == clf["selection"]
        and cls_proof["paired_seeds"] == seeds
        and cls_proof["gpu_label_differences"] == 0
        and cls_proof["runs"] == len(clf["methods"]) * len(seeds),
        "Classifier replay missing",
    )
    areas = area_records(detector, loc_proof, name, seeds)
    real = read(cls / "inputs/test_rows.json")
    require(
        cls_proof["protocol_sha256"] == digest(cls / "protocol.json")
        and cls_proof["source_manifest_sha256"] == digest(cls / "inputs/manifest.json")
        and digest(cls / "inputs/test_rows.json")
        == read(cls / "inputs/manifest.json")["files"]["test_rows.json"],
        "Stale classifier verification",
    )
    return loc, clf, areas, real, cls_proof


def verified_location(detector, name, seed, loc, area, signatures):
    loc_record = read(detector / f"localization/{name}/{seed}/result.json")
    paired(
        signatures,
        "localization",
        seed,
        [loc_record[k] for k in ("full_init", "pair_sha", "gt_sha", "test_sha", "schedule_sha", "steps")],
    )
    require(
        (loc_record["scale"], loc_record["seed"], loc_record["epoch"]) == (name, seed, loc["epochs"])
        and loc_record["protocol_sha"] == digest(detector / "protocol.json")
        and loc_record["manifest_sha"] == loc["set_manifest_sha"],
        "Stale localization result",
    )
    return checked_areas(area, loc_record["metrics"])


def collect(root, names):
    bank = read(root / "checks/bank.json")
    require(digest(root / "data/manifest.json") == bank["manifest_sha"], "Changed input manifest")
    signatures = {}
    rows = []
    for name in names:
        run = root / "eval" / name
        loc, clf, areas, real, proof = verified_inputs(root, name, bank, signatures)
        cls = run / "cls"
        for seed in loc["seeds"]:
            measures = verified_location(run / "loc", name, seed, loc, areas[seed], signatures)
            for method in clf["methods"]:
                require(method in (name, "base"), "Unexpected classifier")
                rec = read(cls / f"runs/{method}/{seed}/result.json")
                paired(signatures, "classification", seed, [rec[k] for k in ("init", "schedule")])
                require(
                    (rec["method"], rec["seed"], rec.get("selection", "final"))
                    == (method, seed, clf["selection"])
                    and rec["protocol"] == proof["protocol_sha256"]
                    and rec["input_manifest"] == proof["source_manifest_sha256"],
                    "Stale classifier result",
                )
                final, comparison = final_results(cls / f"runs/{method}/{seed}", rec, real)
                entry = result_row(method, seed, final["primary"], measures if method == name else None)
                entry.update(comparison)
                rows.append(entry)
    require(len({(r["method"], r["seed"]) for r in rows}) == len(rows), "Duplicate seed or control")
    return rows


def summarize(rows):
    summary = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        samples = [r for r in rows if r["method"] == method]
        require(len({r["seed"] for r in samples}) == len(samples), "Duplicate seed or control")
        require(all(r.keys() == samples[0].keys() for r in samples), "Missing paired metrics")
        stats = {}
        for metric in sorted(
            samples[0].keys() - {"method", "seed", "correct", "images", "selected_epoch"}
        ):
            values = [r[metric] for r in samples]
            stats[metric] = dict(
                mean=mean(values), sample_sd=stdev(values) if len(values) > 1 else None, seeds=len(values)
            )
        summary[method] = stats
    return summary


def table(summary, columns):
    lines = ["|方法|" + "|".join(columns.values()) + "|", "|---|" + "---:|" * len(columns)]
    for method, stats in summary.items():
        cells = [method]
        for k in columns:
            if k not in stats:
                cells.append("—")
                continue
            val = stats[k]
            text = f"{val['mean'] * 100:.2f}"
            if val["sample_sd"] is not None:
                text += f" ± {val['sample_sd'] * 100:.2f}"
            cells.append(text)
        lines.append("|" + "|".join(cells) + "|")
    return lines


def report(root, rows, *, localization_positives=HOLDOUT):
    positives = rows[0]["images"]
    require(all(r["images"] == positives for r in rows), "Mixed classification denominators")
    tracked = "selected_epoch" in rows[0]
    require(all(("selected_epoch" in r) == tracked for r in rows), "Mixed selection protocols")
    if tracked:
        require(
            all(
                math.isclose(
                    r["best_minus_final"], r["best_accuracy_48"] - r["final_accuracy_48"], abs_tol=1e-12
                )
                and r["best_minus_final"] >= 0
                for r in rows
            ),
            "Invalid paired accuracy gap",
        )
    summary = summarize(rows)
    cohort = "补充评测" if positives == HOLDOUT + VALIDATION else "末轮评测"
    columns = {"accuracy": "Top-1", "macro_f1": "Macro F1"}
    columns.update(zip(PRIMARY_LOCALIZATION, ("布种平均 AP", "小缺陷 AP", "PRO")))
    columns.update(ap_p="总体 AP-P", auroc_p="AUROC-P", f1_p="F1-P", auroc_i="AUROC-I")
    lines = [
        f"# ZJU 混合底图{cohort}",
        "",
        f"分类每种子 {positives} 张真实缺陷图，定位每种子 {localization_positives} 张真实缺陷图和 {HOLDOUT} 张独立正常图。"
        f"分类和定位均用末轮权重。下游 {len({r['seed'] for r in rows})} 个种子的均值 ± 样本标准差，单位为 %。",
        "",
        f"每个种子先对四个布种的 AP 等权平均。小缺陷 AP 使用面积占比 ≤ {SMALL_AREA:.0%} 的缺陷图和全部正常图。总体 AP-P 汇集全部像素。",
        "",
        *table(summary, columns),
        "",
    ]
    if "final_accuracy_48" in rows[0]:
        lines.extend(
            [
                f"## 补充对照 · {HOLDOUT + VALIDATION} 张分类验证图",
                "",
                "007–009 参与过生成器验证。最高验证 Top-1 只用于旧协议对照。差值逐种子在同一批图上计算。没有逐轮预测时用 — 表示不可计算。",
                "",
                *table(
                    summary,
                    {
                        "final_accuracy_48": "末轮 Top-1",
                        "best_accuracy_48": "最高验证 Top-1",
                        "best_minus_final": "最佳轮 − 末轮（百分点）",
                    },
                ),
                "",
            ]
        )
    if tracked:
        lines += [
            "本批运行启用了 best_test，逐轮评分覆盖了 010–018。末轮权重按预定训练预算取用，不能把最佳轮的留出子集当作独立测试结果。",
            "",
        ]
    if "base" in summary:
        lines += ["base 是未编辑底图分类对照。每种方法只生成一套图像。", ""]
    keys = dict.fromkeys(k for row in rows for k in row)
    write_csv(root / "paired_seeds.csv", [{**keys, **r} for r in rows])
    atomic_json(root / "paired_summary.json", summary)
    atomic_text(root / "REPORT.md", "\n".join(lines))


def discover_methods(root):
    """Include all named methods. An incomplete evaluation must fail rather than disappear."""
    names = sorted(p.name for p in (root / "eval").iterdir() if p.is_dir() and not p.name.startswith("."))
    require(names, "No methods in the evaluation directory")
    return names


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--methods", nargs="+", help="Default to every method under RUN/eval")
    p.add_argument(
        "--out", type=Path, help="Write a new report directory without changing the source run"
    )
    args = p.parse_args()
    rows = collect(args.root, args.methods or discover_methods(args.root))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    report(args.out or args.root, rows)
