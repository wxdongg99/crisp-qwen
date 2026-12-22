"""Build an offline view from verified full sets and their raw edit diagnostics."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv
from analysis.gallery import write_gallery
from crisp_qwen.core.geometry import SIZE
from crisp_qwen.data.zju.protocol import SMALL_AREA
from crisp_qwen.data.zju.sets import GeneratedSet, fabric
from crisp_qwen.core.naming import valid_name

FIELDS = ("inside", "outside", "far", "edit_ap", "pink_fraction")
NAMES = {"ldm": "LDM Normal 20k", "lora": "共享 LoRA 2k", "patterns": "独立 tail 2k"}


def methods(extra, only_extra=False):
    require(not only_extra or extra, "Specify --extra for the selected gallery")
    names = {} if only_extra else dict(NAMES)
    for spec in extra:
        key, _, label = spec.partition("=")
        require(
            valid_name(key) and key not in names and label.strip() and label not in names.values(),
            "Expected a unique set=label",
        )
        names[key] = label
    return names


def publish(root, extra=(), only_extra=False):
    rows = read(root / "data/manifest.json")
    source = read(root / "checks/bank.json")
    require(source["manifest_sha"] == digest(root / "data/manifest.json"), "Changed input manifest")
    cases = []
    for r in rows:
        key = r["key"]
        images = {
            title: f"data/pairs/{key}/{part}.png"
            for title, part in [("正常底图", "base"), ("Qwen 引导图", "guide"), ("掩膜", "mask")]
        }
        cases.append(
            dict(
                key=key,
                base=r["base"],
                source=r["base_pattern"],
                seed=r["seed"],
                seedLabel="Qwen 种子",
                area=r["area"] / SIZE**2,
                images=images,
                flags=[
                    r["label"],
                    "同布种" if r["label"] == r["base_pattern"] else "跨布种",
                    f"面积 ≤{SMALL_AREA:.0%}"
                    if r["area"] <= SMALL_AREA * SIZE**2
                    else f"面积 >{SMALL_AREA:.0%}",
                ],
            )
        )
    summary = {}
    stats = []
    for name, title in methods(extra, only_extra).items():
        folder = root / "sets" / name
        data = GeneratedSet(folder)
        proof = read(root / f"checks/{name}.json")
        require(data.sha == proof["set_sha"] and proof["paired_sha"] == source["paired_sha"], name)
        with (root / f"edits/{name}/edits.csv").open() as f:
            scores = list(csv.DictReader(f))
        require(len(scores) == len(cases) == len(data.rows), name)
        for c, r, m in zip(cases, data.rows, scores):
            require(
                c["key"] == m["key"] == r["key"] and m["cfg"] == name and r["base"] == c["base"], c["key"]
            )
            path = fabric(folder, r, name) / "image" / f"{r['number']}.png"
            require(digest(path) == r["renders"][name]["file_sha"], path)
            c["images"][title] = str(path.relative_to(root))
            if float(m["pink_fraction"]) > 0:
                c["flags"].append(f"{title} 洋红")
            if float(m["alpha_min"]) < 128:
                c["flags"].append(f"{title} 低 alpha")
            if float(m["far"]) > 10:
                c["flags"].append(f"{title} 远景变化大")
        stats.extend(scores)
        summary[title] = {k: mean(float(s[k]) for s in scores) for k in FIELDS}
    write_csv(root / "edits/all.csv", stats)
    write_gallery(
        root / "GALLERY.html",
        cases,
        summary,
        title="ZJU · Q95 混合底图",
        hint="筛选项会标出洋红、任一像素 alpha < 128 或远景平均变化超过 10 的样本。浏览器显示透明度，评测读取 RGB。",
        notes=(
            "表内均值覆盖全部样本。各组使用相同底图和掩膜。"
            if only_extra
            else "表内均值始终覆盖全量。LDM 使用 200 步，Qwen 使用 40 步。各组使用相同底图和掩膜，LDM 与 Qwen 的随机流不同。"
        ),
        metrics="edits/all.csv",
    )
    print(f"Verified {len(cases)} groups and {len(stats)} outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="SET=LABEL",
        help="Add a verified cohort from the same Q95 bank",
    )
    p.add_argument("--only-extra", action="store_true", help="Show exactly the ordered --extra sets")
    publish(**vars(p.parse_args()))
