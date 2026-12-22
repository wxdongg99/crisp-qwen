"""Static offline visual evidence; the masks stay in the private run folder."""

import argparse
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import read
from research.t2i.t2i_phase_stats import panel, SIGMA, DENSE
from research.t2i.t2i_loss_panel import csv_rows


def plot(root, work, report, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    d = panel(root)
    ink = "#143442"
    dark = "#4b6570"
    colors = ["#ac4318", "#006d65", "#7041a0", "#225daa"]
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.color": dark,
            "ytick.color": dark,
            "text.color": ink,
            "axes.edgecolor": "#bbcdd1",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(12, 10), dpi=125, facecolor="white")

    def title(y, s):
        fig.text(0.061, y, s, weight="bold", fontsize=15)

    title(0.956, "01    同一张验证掩膜，改变噪声强度   /   Leather · cut，500 步")
    tasks = read(work / "inputs/tasks.json")
    job = next(i for i, t in enumerate(tasks) if t["kind"] == "dense" and t["group"] == "leather/cut")
    with np.load(work / "data" / str(job) / "maps.npz") as data:
        masks = [data["gt"] * 255, data["vae"], *data["preview"][50, ::-1]]
    for i, (mask, name) in enumerate(
        zip(masks, ["真实掩膜", "纯 VAE", *(f"t = {t}" for t in SIGMA[::-1])])
    ):
        ax = fig.add_axes([0.06 + 0.15 * i, 0.75, 0.135, 0.162])
        ax.imshow(mask, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(name, color=ink if i < 2 else colors[5 - i], pad=5, fontsize=12)
    fig.text(
        0.061,
        0.721,
        "第一张验证图 · 相同潜变量和噪声 · 单步速度还原，非从零采样。高噪声时更多形状信息需要模型补全。",
        color=dark,
    )
    title(0.667, "02    四条密集轨迹的验证误差   /   圆点为各档最低点")
    for j, t in enumerate(SIGMA[::-1]):
        fig.text(0.608 + j * 0.092, 0.668, "●  " + t, fontsize=11, color=colors[3 - j], weight="bold")
    for i, (g, y) in enumerate(zip(d["dense_groups"], d["dense_draws"][:, 19:].mean(2))):
        left = 0.076 + (i % 2) * 0.47
        bottom = 0.479 - (i // 2) * 0.189
        ax = fig.add_axes([left, bottom, 0.395, 0.13])
        ax.set_title(g, loc="left", weight="bold", fontsize=12, pad=4)
        for t, v in enumerate(y.T):
            w = 100 * (v / v.min() - 1)
            ax.plot(DENSE, w, color=colors[t], lw=1.45)
            ax.scatter(DENSE[w.argmin()], 0, color=colors[t], s=26, zorder=5)
        ax.grid(axis="y", color="#e1eaea", lw=0.7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, min_n_ticks=2))
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.set_xticks([200, 400, 600, 800, 1000])
        ax.set_xlim(185, 1015)
        ax.tick_params(labelsize=10)
    fig.text(
        0.061,
        0.24,
        "横轴为训练步数，纵轴是相对本档最低 MSE 的增幅。四条曲线均从 200 步开始，纵轴范围按缺陷分别设定。",
        color=dark,
    )
    title(0.19, "03    t = 625 的 V 投影   /   28 类去趋势后的相关系数")
    rows = csv_rows(report / "signals.csv")
    cor = {(r["channel"], r["op"]): float(r["r"]) for r in rows if r["t"] == "625"}
    mat = np.array(
        [[cor[f"b{i:02d}_v", op] for i in range(32)] for op in ("level", "lead_speed", "lead_accel")]
    )
    ax = fig.add_axes([0.17, 0.069, 0.685, 0.10])
    cmap = LinearSegmentedColormap.from_list("coolwarm", ["#145ca3", "#f0f3f2", "#b6461b"])
    img = ax.imshow(mat, vmin=-0.45, vmax=0.45, cmap=cmap, aspect="auto")
    ax.set_xticks(range(0, 32, 2))
    ax.set_yticks(range(3), labels=["同期水平", "速度领先 100 步", "加速度领先 100 步"])
    for pos in (9.5, 21.5):
        ax.axvline(pos, color="white", lw=2)
    ax.tick_params(labelsize=10)
    fig.colorbar(img, cax=fig.add_axes([0.873, 0.073, 0.011, 0.09]), ticks=[-0.4, 0, 0.4])
    fig.text(
        0.061,
        0.013,
        "块号从 0 开始。白线分隔浅、中、深层。色块显示方向与强度，提前预警项均未通过多重比较校正。",
        color=dark,
    )
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "report", "dest"):
        p.add_argument(name, type=Path)
    plot(**vars(p.parse_args()))
