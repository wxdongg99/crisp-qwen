"""Static companion figures for the sealed T2I exposure study."""

from pathlib import Path
import argparse
from collections import defaultdict

import numpy as np
from crisp_qwen.core.io import read, require
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_analysis import data
from research.t2i.t2i_gain_bank import DENSE
from research.t2i.t2i_window_select import NEW_SEEDS
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#143546"
DARK = "#203f53"
GREEN = "#047565"
RED = "#b74922"
INDIGO = "#6450a0"
MUTED = "#6a828c"
LIGHT = "#e0e9eb"
SEEDS = dict(zip(NEW_SEEDS, (GREEN, RED)))


def style():
    cjk = next(
        (
            f.name
            for f in font_manager.fontManager.ttflist
            if "Noto Sans CJK" in f.name or "Source Han Sans" in f.name
        ),
        None,
    )
    require(cjk, "A CJK font is required")
    plt.rcParams.update(
        {
            "font.family": cjk,
            "font.size": 10,
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
        }
    )


def frame(ax, axis="both"):
    ax.grid(axis=axis, color=LIGHT, linewidth=0.9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def title(fig, text, subtitle):
    fig.text(0.038, 0.922, text, fontsize=19, weight="bold")
    fig.text(0.039, 0.865, subtitle, fontsize=11.5, color=DARK)


def expert(folder, dest):
    audit = read(folder / "audit.json")
    require(all(digest(folder / f) == h for f, h in audit["files"].items()), "External study changed")
    raw = data(folder / "products.csv")
    phase2 = [v for v in raw if v["phase"] == 2]
    full = len(phase2) == 27
    q = {(v["product"], v["n"]): v for v in raw if v["seed"] == 23}
    products = sorted({p for p, n in q})
    require(len(q) == 27 and len(products) == 9, "Missing nested cohort")
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 6.3), gridspec_kw=dict(width_ratios=[0.92, 1.12]))
    fig.subplots_adjust(left=0.090, right=0.909, wspace=0.40, top=0.75, bottom=0.20)
    title(
        fig,
        "模板数影响最优步数，权重平均改变损失曲线",
        "9 个 MVTec 产品，每个产品选一种缺陷。三种训练规模共用同一组验证掩膜。",
    )
    x = np.array([3, 6, 12])
    ys = np.array([[q[p, n]["best"] for n in x] for p in products])
    frame(a)
    a.set_title("同产品的最低损失位置 · 种子 23", loc="left", pad=14)
    for row in ys:
        a.plot(x, row, color="#92adb6", alpha=0.75, marker=".", lw=1.1)
    mid = np.median(ys, axis=0)
    a.plot(x, x * 80, ls="--", color=RED, label="80 × 张数", lw=2)
    a.plot(x, mid, color=GREEN, label="9 类中位数", marker="o", lw=2.6)
    for k, v in zip(x, mid):
        a.annotate(
            f"{int(v)}",
            (k, v),
            xytext=(7, -12),
            textcoords="offset points",
            color=GREEN,
            weight="bold",
            fontsize=11,
        )
    a.set_xticks(x, ["3 张", "6 张", "12 张"])
    a.set_xlim(2.4, 13.6)
    a.set_ylim(0, max(1420, ys.max() + 60))
    a.set_ylabel("最优训练步数")
    a.legend(frameon=False, loc="upper left")
    a.text(
        0.02,
        0.74,
        f"{int(np.all(np.diff(ys) > 0, axis=1).sum())}/9 个产品严格递增",
        transform=a.transAxes,
        fontsize=10,
        color=MUTED,
    )
    frame(b, "x")
    b.set_title("相对最低损失的平均超额（%）", loc="left", pad=14)
    cohort = [[r for r in raw if r["phase"] == 1], phase2 if full else [r for r in phase2 if r["n"] == 6]]
    keys = [
        "fixed500",
        "fixed250",
        "raw80",
        "raw80_coarse",
        "ema80",
        "ema100",
        "ema_lag",
        "ema100_self",
        "ema100_joint",
    ]
    labels = [
        "固定 500",
        "固定 250",
        "原始 80n · 间隔 50",
        "原始 80n · 间隔 100",
        "EMA 80n",
        "EMA 100n",
        "EMA 80n + 100",
        "EMA 100n · 自身最低",
        "EMA 100n · 联合最低",
    ]
    y = np.arange(len(labels))
    b.axvline(0, color=DARK, lw=0.8)
    b.axvline(2, color=INDIGO, ls="--", lw=1.2)
    for xs, sign, clr, lab in zip(
        cohort,
        [-1, 1],
        [MUTED, GREEN],
        ["发现组 18 次", "复核组 27 次" if full else "复核进度 · 仅 6 张组 9 次"],
    ):
        z = np.array([np.mean([r[k] for r in xs]) for k in keys])
        b.barh(y + sign * 0.185, z, height=0.34, color=clr, label=lab)
        for yy, val in zip(y + sign * 0.185, z):
            b.annotate(
                f"{val:.2f}",
                (max(0, val), yy),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=clr,
                fontsize=9.5,
            )
    b.set_yticks(y, labels)
    b.invert_yaxis()
    b.set_xlim(left=min(-0.75, b.get_xlim()[0]), right=max(13.8, b.get_xlim()[1]))
    b.legend(loc="lower right", frameon=False)
    fig.text(
        0.039,
        0.093,
        "前七行以原始权重每 50 步的最低损失作分母，允许负值。最后两行分别以 EMA 自身最低点和两套权重的联合最低点作分母。",
        fontsize=10.5,
        color=DARK,
    )
    fig.text(
        0.039,
        0.04,
        "训练上限随模板数变化，部分轨迹存在验证驱动的提前结束。灰线表示单个产品，紫色虚线为 2% 目标。",
        fontsize=10.5,
        color=DARK,
    )
    fig.savefig(dest, dpi=155, facecolor="white")
    plt.close(fig)


def plot_series(base, variant):
    out = defaultdict(list)
    for v in data(base / "report/loss.csv"):
        if v["variant"] == variant:
            out[v["seed"], v["group"]].append((v["step"], v["mse"]))
    return {k: np.array(sorted(p)).T for k, p in out.items()}


def smooth(base, dest):
    a, b = [plot_series(base, k) for k in ("raw", "ema")]
    fig, axes = plt.subplots(4, 2, figsize=(13.6, 10.6), sharey="row")
    fig.subplots_adjust(left=0.10, right=0.965, top=0.82, bottom=0.09, hspace=0.38, wspace=0.12)
    title(
        fig,
        "同一条训练轨迹上，EMA 是否让选步更稳？",
        "每 10 步保存原始和 EMA 权重。两条曲线都相对本行、本种子原始权重的最低损失归一化，负值表示低于该最低点。",
    )
    jobs = {j["group"]: len(j["ids"]) for j in read(base / "bank/plan.json") if j["dense"]}
    for row, g in enumerate(DENSE):
        for col, seed in enumerate(NEW_SEEDS):
            ax = axes[row, col]
            frame(ax)
            n = jobs[g]
            if row == 0:
                ax.set_title(f"训练种子 {seed}", loc="left", pad=10)
            if not col:
                ax.set_ylabel(f"{g}   ·   {n} 张", fontsize=11, weight="bold")
            xi, init = a[seed, g]
            ref = init.min()
            ax.axhline(0, color=DARK, lw=0.75)
            ax.axhspan(0, 5, color="#eef6f2")
            for curve, c, step, mark in ((a, MUTED, 80 * n, "s"), (b, GREEN, 100 * n, "o")):
                t, y = curve[seed, g]
                y = (y / ref - 1) * 100
                ax.plot(t, y, color=c, linewidth=1.6)
                val = y[t == step][0]
                ax.scatter(step, val, color=c, marker=mark, edgecolor="white", s=68, zorder=4)
                ax.axvline(step, color=c, ls=":", lw=1)
            ax.set_xlim(80, xi.max() + 22)
            ax.set_xticks([100, *range(250, int(xi.max()) + 1, 250)])
            if row == len(DENSE) - 1:
                ax.set_xlabel("训练步数")
    items = [
        Line2D([], [], lw=2, color=c, label=lab, marker=m)
        for c, lab, m in [(MUTED, "原始权重 · 方块为 80n", "s"), (GREEN, "逐步 EMA · 圆点为 100n", "o")]
    ]
    fig.legend(handles=items, loc="upper right", bbox_to_anchor=(0.978, 0.963), frameon=False)
    fig.text(
        0.045,
        0.028,
        "纵轴为平均速度 MSE 的相对超额（%）。曲线早期的波动与后期的最低点分别检查。",
        fontsize=11,
        color=DARK,
    )
    fig.savefig(dest, dpi=152, facecolor="white")
    plt.close(fig)


def isolation(root, dest):
    """One column per exclusion length; show selection and post-hoc optima separately."""
    fig, axes = plt.subplots(
        4, 4, figsize=(17.2, 10.8), gridspec_kw={"width_ratios": [1.1, 0.95, 1.1, 0.95]}
    )
    fig.subplots_adjust(left=0.077, right=0.982, top=0.82, bottom=0.085, wspace=0.27, hspace=0.49)
    title(
        fig,
        "隔离一张训练原图后，收益转负的时刻是否接近验证最低点？",
        "信噪比每个隔离期计算一次，训练侧选步先封存。超额按各条轨迹自己的候选最低损失归一化。",
    )
    marks = [Line2D([], [], color=c, label="种子 " + str(s), lw=2.5) for s, c in SEEDS.items()]
    marks.extend(
        Line2D([], [], color=INK, label=lab, marker=m, ls="none", ms=8)
        for m, lab in [("o", "主规则选中"), ("*", "验证最低"), ("x", "未触发，取末步")]
    )
    fig.legend(
        handles=marks, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.98, 0.96), fontsize=10
    )
    for ci, span in enumerate((100, 200)):
        base = root / str(span)
        chosen = {
            (v["seed"], v["group"]): v
            for v in data(base / "report/selected.csv")
            if v["arm"] == span and v["method"] == "isolated_rank"
        }
        curves = plot_series(base, "raw")
        all_blocks = [q for q in data(base / "locked/blocks.csv") if q["arm"] == span]
        axes[0, ci * 2].set_title(f"{span} 步隔离 · 信噪比", loc="left", pad=15)
        axes[0, ci * 2 + 1].set_title("验证超额（%）", loc="left", pad=15)
        for j, g in enumerate(DENSE):
            a, b = axes[j, 2 * ci : 2 * ci + 2]
            if ci == 0:
                a.set_ylabel(g, weight="bold", fontsize=12)
            a.axhline(0, color="#9aadb4", lw=0.7)
            b.axhspan(0, 5, color="#dcefe8")
            for seed, c in SEEDS.items():
                row = chosen[seed, g]
                sub = [q for q in all_blocks if q["seed"] == seed and q["group"] == g]
                x = np.array([q["step"] for q in sub])
                z = np.array([q["snr"] for q in sub])
                a.plot(x, z, color=c, lw=1.55, marker=".", ms=6)
                a.plot(x, [q["threshold"] for q in sub], color=c, lw=0.95, ls="--")
                t, ys = curves[seed, g]
                y = 100 * (ys / ys.min() - 1)
                b.plot(t, y, color=c, lw=1.4)
                for ax, xt, yt in ((a, x, z), (b, t, y)):
                    s = row["step"]
                    m = "o" if row["alarm"] else "x"
                    ax.scatter(s, yt[xt == s][0], color=c, s=48, marker=m, zorder=4)
                b.scatter(
                    t[y.argmin()], 0, color=c, marker="*", s=109, zorder=5, edgecolors="white", lw=0.4
                )
            for ax in (a, b):
                frame(ax)
                ax.set_xlim(60 if ax is a else 160, 1040)
                ax.set_xticks([200, 400, 600, 800, 1000])
                ax.tick_params(labelsize=9)
            b.set_ylim(bottom=-max(0.7, b.get_ylim()[1] * 0.06))
    fig.text(
        0.037,
        0.028,
        "虚线为随有效秩变化的阈值。浅绿色表示超额不超过 5%。主规则需要批内收益为正、信噪比低于或等于阈值，连续两个隔离期确认，取前一个期末。",
        fontsize=11,
        color=DARK,
    )
    fig.savefig(dest, dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("expert", "smooth", "isolation"))
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    style()
    {"expert": expert, "smooth": smooth, "isolation": isolation}[a.mode](a.root, a.output)
