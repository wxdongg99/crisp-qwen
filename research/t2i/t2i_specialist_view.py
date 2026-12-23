"""Offline comparison of native masks, intermediate estimates and fixed-panel metrics."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_view import numeric
from research.t2i.t2i_split_view import central
from research.t2i.t2i_split_figure import CASES
from research.t2i.t2i_split_render import SEEDS
from research.t2i.t2i_split_score import unpack, names
from research.t2i.t2i_mask_render import valid
from research.t2i.t2i_specialist_score import METHODS, masks

# Template order: completed routes, then the step-25 estimates of the three prefixes.
PAIRS = ("AC", "AE", "CE", "CH", "EH")


def filmstrip(images):
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(images, axis=1)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def series(root, prior, job, mode, audit, eh=None, previous=None):
    arms = "ABCEFGH" if eh else METHODS
    anchor = eh or root
    first, n = SEEDS[mode]
    records, changes = [], []
    for key in names(job, mode, n):
        meta = root / "results" / key / "full.json"
        scores = anchor / "scores" / (key + ".json")
        old = prior / "results" / key
        require(
            digest(meta) == audit[key]["run"]
            and digest(scores) == (previous if eh else audit)[key]["scores"]
            and digest(meta.parent / "masks.npz") == read(meta)["sha"]
            and digest(old / "masks.npz") == read(old / "run.json")["sha"],
            "Changed visualization inputs",
        )
        values = masks(prior, anchor, key)
        if eh:
            history = eh / "results" / key
            require(
                digest(history / "full.json") == previous[key]["run"]
                and digest(history / "masks.npz") == read(history / "full.json")["sha"],
                "Prior gallery drift",
            )
            extra = masks(prior, root, key, "FG")
            values.update(F=extra["F"], G=extra["G"])
        estimates = unpack(old)[4:]
        for frame in zip(*(values[a] for a in arms), *estimates, values["preview"]):
            records.append(dict(png=filmstrip(frame), ok=[valid(m) for m in frame[: len(arms)]]))
        changes.extend(v["effects"] for v in read(scores)["rows"] if v["arm"] == "E")
    require(len(records) == len(changes) == n, "Unpaired gallery")
    return dict(first=first, center=int(central(changes, PAIRS)), frames=records)


def crop(images):
    y, x = np.nonzero(images.any(0))
    w = min(256, max(22, int(np.ceil(1.2 * max(np.ptp(y) + 1, np.ptp(x) + 1)))))
    i, j = [max(0, min(256 - w, int((a.min() + a.max() + 1 - w) // 2))) for a in (y, x)]
    return w, images[:, i : i + w, j : j + w]


def contact(gallery, path, extended=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"], "text.color": "#162e3a"})
    fig = plt.figure(figsize=(13.6, 9.3), dpi=125, facecolor="#f8f7f3")
    cmap = ListedColormap(["#142935", "#eff6f8", "#ff9261", "#3fe2c8"])
    fig.text(
        0.03,
        0.937,
        "同一起点续训，改变噪声范围对掩膜的影响"
        if extended
        else "同一份初始噪声下，五条路线生成的缺陷掩膜",
        size=21,
        weight="bold",
    )
    fig.text(
        0.03,
        0.891,
        "每行使用相同裁剪框，显示主组中变化接近中位数的种子。末两列以 C 为参照，保留实际位置和尺度。",
        size=12,
        color="#4b6169",
    )
    titles = (
        "A   300 步",
        "B   800 步",
        "C   300 → 800",
        "E   末段续训",
        "H   独立分段",
        "C → E",
        "C → H",
    )
    if extended:
        titles = (
            "C   300 → 800",
            "E   t < 250",
            "F   t < 375",
            "G   t < 500",
            "H   独立分段",
            "C → F",
            "C → G",
        )
    for i, g in enumerate(CASES):
        sample = gallery[g]
        arr = sample["frames"][sample["center"]]["png"]
        with Image.open(io.BytesIO(base64.b64decode(arr))) as im:
            tiles = np.split(np.asarray(im), 10 if extended else 8, axis=1)
            masks = np.stack(tiles[2:7] if extended else tiles[:5])
        w, cropped = crop(masks)
        c = cropped[0 if extended else 2]
        targets = cropped[2:4] if extended else cropped[3:5]
        y = 0.63 - i * 0.181
        fig.text(0.03, y + 0.092, g, size=12, weight="bold")
        fig.text(0.03, y + 0.058, f"种子 {sample['first'] + sample['center']}", size=10, color="#52696f")
        fig.text(0.03, y + 0.031, f"视野 {w} × {w}", size=10, color="#52696f")

        def delta(v):
            return np.select([c & v, c, v], [1, 2, 3], 0)

        for j, frame in enumerate((*cropped, *map(delta, targets))):
            ax = fig.add_axes([0.163 + j * 0.116 + 0.011 * (j >= 5), y, 0.108, 0.108 * 13.6 / 9.3])
            ax.imshow(frame, cmap=cmap, interpolation="nearest", vmin=0, vmax=3)
            ax.set_axis_off()
            if not i:
                ax.set_title(titles[j], size=12, pad=11, weight="bold")
    fig.text(0.03, 0.033, "差异图", size=11, weight="bold")
    for x, label, color in (
        (0.105, "共同前景", "#eff6f8"),
        (0.235, "仅 C 有", "#ff9261"),
        (0.35, "仅新方案有", "#3fe2c8"),
    ):
        fig.text(
            x,
            0.033,
            "  ",
            bbox=dict(boxstyle="round,pad=.12", facecolor=color, edgecolor="#809099", linewidth=0.5),
        )
        fig.text(x + 0.021, 0.033, label, size=11)
    fig.text(
        0.97,
        0.033,
        "Qwen Image 2.1    /    MVTec + VisA    /    256 × 256",
        ha="right",
        color="#52696f",
        size=10,
    )
    fig.savefig(path)
    plt.close(fig)


def selection_figure(data, path):
    """Show the primary ranking and the distribution behind the difference of two means."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    ink, teal, orange = "#183342", "#087765", "#ba4e2b"
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "text.color": ink,
            "xtick.color": "#486371",
            "ytick.color": ink,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(14, 9), dpi=125, facecolor="#f8f8f4")
    rows = sorted(data["validation-means"], key=lambda r: r["loss"])
    values = {(v["group"], v["arm"]): v["loss"] for v in data["validation"]}
    deltas = sorted(((v - values[g, "F"]) * 1e4, g) for (g, k), v in values.items() if k == "G")
    colors = {"C": teal, "E": "#997335", "F": orange, "G": "#2b66a0"}
    fig.text(0.04, 0.934, "分阶段训练如何改变总验证损失？", fontsize=22, weight="bold")
    fig.text(
        0.04,
        0.887,
        "28 类等权   /   每类 3 张真实留出掩膜   /   每图 4 组噪声   /   t = 125、375、625、875",
        fontsize=12,
        color="#496570",
    )
    fig.text(0.04, 0.81, "01   四档总验证 MSE，越低越好", size=15, weight="bold")
    fig.text(0.53, 0.81, "02   逐类配对差   G − F   × 10⁴", size=15, weight="bold")

    def style(ax):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe6e5", lw=0.8)
        ax.invert_yaxis()

    left = fig.add_axes([0.072, 0.438, 0.34, 0.344], facecolor="none")
    style(left)
    left.set_yticks(range(len(rows)), [r["arm"] for r in rows])
    lo = rows[0]["loss"] - 0.00015
    left.set_xlim(lo, rows[-1]["loss"] + 0.00045)
    left.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    left.set_xticks([0.0186, 0.0190, 0.0194, 0.0198, 0.0202])
    for i, row in enumerate(rows):
        x = row["loss"]
        c = colors.get(row["arm"], "#546879")
        left.hlines(i, lo, x, color=c, lw=2, alpha=0.55)
        left.scatter(x, i, s=72, color=c, zorder=2)
        left.text(x + 0.00005, i, f"{x:.6f}", color=c, size=11, va="center", weight="bold")
    fig.text(0.04, 0.336, "03   低噪声两档的损失", size=15, weight="bold")
    for i, k in enumerate(("方案", "C", "E", "F", "G", "H")):
        row = next((r for r in rows if r["arm"] == k), None)
        line = [
            k,
            *(["t = 375", "t = 125"] if row is None else [f"{row[t]:.6f}" for t in ("t375", "t125")]),
        ]
        for x, text in zip((0.056, 0.144, 0.27), line):
            fig.text(
                x,
                0.292 - 0.036 * i,
                text,
                size=11,
                weight="bold" if not i else "normal",
                color=colors.get(k, ink),
            )
    right = fig.add_axes([0.69, 0.122, 0.262, 0.646], facecolor="none")
    style(right)
    right.set_ylim(len(deltas) - 0.5, -0.5)
    right.set_yticks(range(len(deltas)), [g for _, g in deltas])
    right.tick_params(axis="y", labelsize=9)
    right.axvline(0, color="#516f7a", lw=0.9)
    right.set_xlim(min(x for x, _ in deltas) - 2.7, max(x for x, _ in deltas) + 3)
    for i, (x, _) in enumerate(deltas):
        c = teal if x < 0 else orange
        right.barh(i, x, height=0.52, color=c)
        right.text(
            x + (0.21 if x >= 0 else -0.21),
            i,
            f"{x:+.2f}",
            va="center",
            ha="left" if x >= 0 else "right",
            color=c,
            size=9,
        )
    n = sum(x < 0 for x, _ in deltas)
    fig.text(
        0.04,
        0.037,
        "C 使用原 300 和 800 步权重，F 与 G 分别在 t < 375 和 t < 500 续训。",
        size=10,
        color="#476370",
    )
    fig.text(
        0.53, 0.037, f"绿色表示 G 更低（{n} 类）     橙色表示 F 更低（{len(deltas) - n} 类）", size=11
    )
    fig.savefig(path)
    plt.close(fig)


def run(root, prior, out, eh=None):
    report = root / "report"
    audit = read(report / "batches.json")
    tables = (
        "arms",
        "stages",
        "validation",
        "validation-means",
        "cross-time",
        "curve",
        "contrasts",
        "changes",
        "joint",
    )
    data = {k: [numeric(v) for v in csv_rows(report / (k + ".csv"))] for k in tables}
    previous = read(eh / "report/batches.json") if eh else None
    data["preview"] = [numeric(v) for v in csv_rows((eh or root) / "report/preview.csv")]
    if eh:
        if (report / "probe312.csv").exists():
            data["probe"] = [numeric(v) for v in csv_rows(report / "probe312.csv")]
            require(len(data["probe"]) == 28, "Incomplete midpoint diagnostic")
        data["ranking"] = [numeric(v) for v in csv_rows(report / "loss-rank.csv")]
        data["sensitivity"] = [numeric(v) for v in csv_rows(report / "loss-sensitivity.csv")]
    jobs = read(prior / "inputs/plan.json")
    data["times"] = read(root / "conditions/jobs.json")["times"]
    data["gallery"] = {
        m: {j["group"]: series(root, prior, j, m, audit, eh, previous) for j in jobs} for m in SEEDS
    }
    require(
        sum(len(s["frames"]) for mode in data["gallery"].values() for s in mode.values()) == 2688,
        "Missing samples",
    )
    out.mkdir(exist_ok=True, parents=True)
    contact(data["gallery"]["main"], out / "paired.png", bool(eh))
    if eh:
        selection_figure(data, out / "selection.png")
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    atomic_text(
        out / "index.html", Path(__file__).with_suffix(".html").read_text().replace("__EVIDENCE__", body)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--eh", type=Path, help="Original E/H gallery inputs for the extended comparison")
    run(**vars(p.parse_args()))
