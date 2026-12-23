"""Build a standalone gradient probe viewer from locked records and a separate post-hoc report."""

import argparse
import json
from pathlib import Path

import numpy as np
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gradient_select import PRIMARY
from research.t2i.t2i_gradient_score import verify
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_view import numeric

CHANNELS = (
    "gain",
    "proxy",
    "cos",
    "normalized",
    "conflict",
    "rank",
    "self_gain",
    "positive",
    "early_cos",
    "mid_cos",
    "late_cos",
    "q_cos",
    "k_cos",
    "v_cos",
    "o_cos",
)


def payload(root):
    report = root / "report"
    info = read(report / "score.json")
    require(
        info["seal"] == verify(root) and all(digest(report / f) == v for f, v in info["files"].items()),
        "Report changed",
    )
    tasks = read(root / "bank/tasks.json")
    signals = csv_rows(root / "locked/signals.csv")
    with np.load(root / "locked/layers.npz", allow_pickle=False) as z:
        keys = z["keys"].tolist()
        layers = z["values"]
        fields = z["fields"].tolist()
    losses = {
        (q["panel"], q["group"], int(q["step"])): float(q["mse"]) for q in csv_rows(report / "loss.csv")
    }
    choices = [numeric(q) for q in csv_rows(report / "selected.csv")]
    runs = []
    for task in tasks:
        p = "dense" if task["dense"] else "original"
        g = task["group"]
        rows = [q for q in signals if q["panel"] == p and q["group"] == g]
        s = [int(q["step"]) for q in rows[::4]]
        idx = [keys.index(f"{task['index']}/{step}") for step in s]
        curves = {
            k: np.array([float(q[k]) for q in rows]).reshape(-1, 4).round(8).tolist() for k in CHANNELS
        }
        runs.append(
            dict(
                panel=p,
                group=g,
                n=len(task["ids"]),
                steps=s,
                loss=[losses.get((p, g, k)) for k in s],
                signals=curves,
                choices={q["method"]: q for q in choices if q["panel"] == p and q["group"] == g},
                layers={
                    k: layers[idx, fields.index(k)].round(6).tolist() for k in ("cos", "conflict", "rank")
                },
            )
        )
    return dict(
        runs=runs,
        summary=[numeric(q) for q in csv_rows(report / "summary.csv")],
        cost=read(root / "checks/cost.json")["results"],
    )


def control(data, small):
    report = small / "report"
    data["other"] = [numeric(r) for r in csv_rows(report / "summary.csv")]
    rows = csv_rows(small / "locked/signals.csv")
    picks = csv_rows(report / "selected.csv")
    for r in data["runs"]:

        def subset(records):
            return [q for q in records if q["group"] == r["group"] and q["panel"] == r["panel"]]

        rec = subset(rows)
        require([int(v["step"]) for v in rec[::4]] == r["steps"], "Wrong supplemental trajectory")
        for field in ("gain", "proxy", "self_gain"):
            r["signals"]["small_" + field] = (
                np.array([float(v[field]) for v in rec]).reshape(-1, 4).round(8).tolist()
            )
        r["other"] = {q["method"]: numeric(q) for q in subset(picks)}


def plot(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "font.size": 10,
            "text.color": "#19373e",
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(14, 9), dpi=120, facecolor="#f7f7f1")
    fig.text(0.05, 0.933, "跨模板收益转负时，验证损失见底了吗？", fontsize=22, weight="bold")
    fig.text(
        0.05,
        0.887,
        "同一条训练轨迹上下对齐。上图为事后验证，下图为过去 30 步的训练模板平均收益。阴影显示选择点至确认点。",
        color="#4f626b",
        fontsize=12,
    )
    for i, run in enumerate(r for r in data["runs"] if r["panel"] == "dense"):
        left = 0.066 + 0.49 * (i % 2)
        y = 0.515 - 0.408 * (i // 2)
        x = np.array(run["steps"])
        score = run["choices"][PRIMARY]
        low = np.array([v or np.nan for v in run["loss"]])
        gains = 100 * np.array(run["signals"]["gain"]).mean(1)
        smooth = np.convolve(gains, np.ones(3) / 3, mode="valid")
        fig.text(left, y + 0.31, run["group"], weight="bold", size=13)
        fig.text(
            left + 0.396,
            y + 0.31,
            "选 %d   /   最低 %d   /   超额 %.2f%%" % (score["selected"], score["best"], score["excess"]),
            ha="right",
        )
        for j in range(2):
            ax = fig.add_axes([left, y + (0.146 if j == 0 else 0), 0.396, 0.14], facecolor="white")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(True, alpha=0.16)
            ax.set_xlim(190, 1010)
            ax.axvspan(score["selected"], score["cost"], color="#d88a4c", alpha=0.26)
            ax.axvline(score["best"], color="#087665", lw=1.5, ls="--")
            ax.axvline(score["selected"], color="#cc4c1c", lw=1.6)
            if j == 0:
                ax.plot(x, 100 * (low / np.nanmin(low) - 1), lw=1.55, color="#284866")
                ax.set_ylabel("超额 (%)")
                ax.set_xticklabels([])
            else:
                ax.axhline(0, color="#566776", alpha=0.8, lw=1)
                ax.plot(x[2:], smooth, color="#733e77", lw=1.4)
                ax.set_ylabel("收益 (%)")
    fig.text(
        0.06,
        0.036,
        "橙色实线　无验证选步　　绿色虚线　最低验证损失　　横轴　训练步数　　仅比较 200–1,000 步，每 10 步一次。",
        size=11,
    )
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("small", type=Path)
    a = p.parse_args()
    d = payload(a.root)
    from research.t2i.t2i_gradient_compare import combine

    combine(a.root, a.small)
    control(d, a.small)
    d["dose"] = [numeric(q) for q in csv_rows(a.root / "comparison/dose.csv") if q["panel"] == "original"]
    plot(d, a.root / "gradient.png")
    text = json.dumps(d, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    atomic_text(
        a.root / "index.html", Path(__file__).with_suffix(".html").read_text().replace("__GRADS__", text)
    )
