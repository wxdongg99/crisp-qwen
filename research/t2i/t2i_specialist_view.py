"""Offline five-way comparison of native masks, intermediate estimates and fixed-panel metrics."""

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

# Template order: five completed routes, then the step-25 estimates of the three prefixes.
PAIRS = ("AC", "AE", "CE", "CH", "EH")


def filmstrip(images):
    buf = io.BytesIO()
    Image.fromarray(np.concatenate(images, axis=1)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def series(root, prior, job, mode, audit):
    first, n = SEEDS[mode]
    records, changes = [], []
    for key in names(job, mode, n):
        meta = root / "results" / key / "full.json"
        scores = root / "scores" / (key + ".json")
        old = prior / "results" / key
        require(
            digest(meta) == audit[key]["run"]
            and digest(scores) == audit[key]["scores"]
            and digest(meta.parent / "masks.npz") == read(meta)["sha"]
            and digest(old / "masks.npz") == read(old / "run.json")["sha"],
            "Changed visualization inputs",
        )
        values = masks(prior, root, key)
        estimates = unpack(old)[4:]
        for frame in zip(*(values[a] for a in METHODS), *estimates, values["preview"]):
            records.append(dict(png=filmstrip(frame), ok=[valid(m) for m in frame[:5]]))
        changes.extend(v["effects"] for v in read(scores)["rows"] if v["arm"] == "E")
    require(len(records) == len(changes) == n, "Unpaired gallery")
    return dict(first=first, center=int(central(changes, PAIRS)), frames=records)


def crop(images):
    y, x = np.nonzero(images.any(0))
    w = min(256, max(22, int(np.ceil(1.2 * max(np.ptp(y) + 1, np.ptp(x) + 1)))))
    i, j = [max(0, min(256 - w, int((a.min() + a.max() + 1 - w) // 2))) for a in (y, x)]
    return w, images[:, i : i + w, j : j + w]


def contact(gallery, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"], "text.color": "#162e3a"})
    fig = plt.figure(figsize=(13.6, 9.3), dpi=125, facecolor="#f8f7f3")
    cmap = ListedColormap(["#142935", "#eff6f8", "#ff9261", "#3fe2c8"])
    fig.text(0.03, 0.937, "同一份初始噪声下，五条路线生成的缺陷掩膜", size=21, weight="bold")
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
    for i, g in enumerate(CASES):
        sample = gallery[g]
        arr = sample["frames"][sample["center"]]["png"]
        with Image.open(io.BytesIO(base64.b64decode(arr))) as im:
            masks = np.stack(np.split(np.asarray(im), 8, axis=1)[:5])
        w, (a, b, c, e, h) = crop(masks)
        y = 0.63 - i * 0.181
        fig.text(0.03, y + 0.092, g, size=12, weight="bold")
        fig.text(0.03, y + 0.058, f"种子 {sample['first'] + sample['center']}", size=10, color="#52696f")
        fig.text(0.03, y + 0.031, f"视野 {w} × {w}", size=10, color="#52696f")

        def delta(v):
            return np.select([c & v, c, v], [1, 2, 3], 0)

        for j, frame in enumerate((a, b, c, e, h, delta(e), delta(h))):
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


def run(root, prior, out):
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
        "preview",
        "joint",
    )
    data = {k: [numeric(v) for v in csv_rows(report / (k + ".csv"))] for k in tables}
    jobs = read(prior / "inputs/plan.json")
    data["times"] = read(root / "conditions/jobs.json")["times"]
    data["gallery"] = {m: {j["group"]: series(root, prior, j, m, audit) for j in jobs} for m in SEEDS}
    require(
        sum(len(s["frames"]) for mode in data["gallery"].values() for s in mode.values()) == 2688,
        "Missing samples",
    )
    out.mkdir(exist_ok=True, parents=True)
    contact(data["gallery"]["main"], out / "paired.png")
    body = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    atomic_text(
        out / "index.html", Path(__file__).with_suffix(".html").read_text().replace("__EVIDENCE__", body)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
