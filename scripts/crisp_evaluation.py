"""Use new_crisp's own downstream programs, without projecting their data onto ZJU splits."""

import argparse
import math
import re
from types import SimpleNamespace
from pathlib import Path

from experiment_runner import Job
from crisp_eval.protocol import (
    classification_scores as classification_scores,
    selection as selection,
    check_pair as check_pair,
)
from zju_common import atomic_json, atomic_text, read, require


def native_jobs(root, plan):
    out = root / "eval" / plan.method
    common = (
        "--sample_name",
        plan.category,
        "--mvtec_path",
        root / "units/mvtec-input",
        "--generated_data_path",
        root / "sets" / plan.method,
    )
    if getattr(plan, "eval_epochs", None):
        common += ("--epochs", plan.eval_epochs)
    jobs = []
    if len(plan.labels) > 1:
        jobs.append(
            Job(
                "native-cls",
                "train-classification.py",
                (*common, "--checkpoint_path", out / "cls"),
                (root / "workflow/native-cls.log",),
                "native",
            )
        )
    jobs.append(
        Job(
            "native-loc",
            "train-localization.py",
            (*common, "--save_path", out / "loc", "--log_path", out / "logs"),
            (root / "workflow/native-loc.log", out / "loc"),
            "native",
        )
    )
    return jobs


def classification(text, total):
    """Native train-classification prints an accuracy per batch of at most 100 images."""
    sizes = [min(total - i, 100) for i in range(0, total, 100)]
    scores = []
    for epoch in re.split(r"Epoch:\s*\d+", text)[1:]:
        values = re.findall(r"Accuracy:\s*([0-9.]+)", epoch)
        require(len(values) == len(sizes), "Missing or unexpected native classification batches")
        hits = [round(float(v) * n) for n, v in zip(sizes, values)]
        require(
            all(
                0 <= h <= n and abs(h / n - float(v)) <= 0.000051 for h, n, v in zip(hits, sizes, values)
            ),
            "Unexpected native accuracy",
        )
        scores.append(sum(hits) / total)
    require(scores, "Empty native classifier log")
    return scores


def localization(text):
    scores = []
    for epoch in re.split(r"Epoch:\s*\d+", text)[1:]:
        row = {}
        for label, key in (
            ("AUC Image", "auroc_i"),
            ("AP Image", "ap_i"),
            ("AUC Pixel", "auroc_p"),
            ("AP Pixel", "ap_p"),
            ("PRO Pixel", "pro"),
        ):
            (value,) = re.findall(re.escape(label) + r":\s*([^\s]+)", epoch)
            row[key] = float(value)
        require(all(math.isfinite(v) for v in row.values()), "Invalid native metrics")
        scores.append(row)
    require(scores, "Empty native detector log")
    return scores


def report(root):
    meta = read(root / "experiment.json")
    units = root / "units"
    bank = read(units / "cohort.json")
    logs = root / "workflow"
    total = sum(
        len(u[k])
        for u in (read(units / n / "data/unit.json") for n in meta["labels"])
        for k in ("val", "holdout")
    )
    loc = localization((logs / "native-loc.log").read_text())
    cls = classification((logs / "native-cls.log").read_text(), total) if len(meta["labels"]) > 1 else []
    if meta.get("eval_epochs"):
        require(
            len(loc) == meta["eval_epochs"] and (not cls or len(cls) == len(loc)),
            "Incomplete native evaluation",
        )
    result = dict(
        category=meta["category"],
        defects=total,
        normals=bank["test_normals"],
        classification=cls,
        localization=loc,
    )
    lines = [
        f"# {meta['spec']['name']} · {meta['category']} · {meta['method']}",
        "",
        f"使用 new_crisp 原生脚本。每类排序后前三分之一向下取整用于生成器训练。评测包含剩余 {total} 张缺陷图，包含生成器诊断样本，定位另含 {bank['test_normals']} 张正常图。",
        "",
        "下列为各程序末轮日志，单位 %。原生程序按各自的评测成绩选存档，末轮可能与存档不同。无需与 ZJU 的留出成绩合并。",
        "",
    ]
    if cls:
        lines.append(f"分类 Top-1（第 {len(cls)} 轮）为 {100 * cls[-1]:.2f}%。")
        if total > 100:
            lines.append("按批次大小还原全部正确张数，原生分类器存档按最后一个批次选轮。")
    else:
        lines.append("只选择一种缺陷，跳过单类分类。")
    lines.extend(
        [
            "",
            f"定位（第 {len(loc)} 轮）",
            "",
            "|AUROC-I|AP-I|AUROC-P|AP-P|PRO|",
            "|---:|---:|---:|---:|---:|",
            "|" + "|".join(f"{100 * v:.2f}" for v in loc[-1].values()) + "|",
            "",
            "|缺陷|有效文件数|不同掩膜像素图|跳过数|复用次数|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, entry in bank["mask_inventory"].items():
        lines.append(
            f"|{label}|{entry['distinct_files']}|{entry['unique_masks']}|{len(entry['invalid'])}|{entry['reused']}|"
        )
    atomic_json(root / "native.json", result)
    atomic_text(root / "REPORT.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("action", choices=["pack", "fit", "report"], nargs="?", default="report")
    parser.add_argument("task", choices=["cls", "loc"], nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    plan = SimpleNamespace(**read(a.run / "experiment.json"))
    if not hasattr(plan, "seeds"):
        require(a.action == "report", "Legacy plans support the original evaluation path")
        report(a.run)
    else:
        from crisp_eval import workflow

        if a.action == "fit":
            workflow.fit(a.run, plan, a.task, a.seed)
        elif a.action == "pack":
            workflow.pack(a.run, plan)
        else:
            workflow.report(a.run, plan)
