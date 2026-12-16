"""Visualize the mean 8x8 phase residual without selecting a particular texture."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties


def chart(root, font):
    stats = list(csv.DictReader((root / "summary.csv").open()))
    records = json.loads((root / "inputs/pairs.json").read_text())
    fig = plt.figure(figsize=(11.2, 6.45), dpi=145, facecolor="#f8fafb")

    def text(x, y, t, size=12, color="#153146", center=False):
        fig.text(
            x,
            y,
            t,
            fontsize=size,
            color=color,
            fontproperties=FontProperties(fname=font),
            ha="center" if center else "left",
            va="center",
        )

    text(0.04, 0.947, "ZJU 织物重建   /   72 张图的平均周期残差", 18)
    text(
        0.04,
        0.89,
        "同一颜色标尺，白色为零。蓝色表示重建偏暗，橙色表示偏亮。每张小图下方为平均棋盘幅度（灰阶）。",
        11,
        "#486173",
    )
    cmap = LinearSegmentedColormap.from_list("res", ["#1257a2", "#f9fbff", "#d25011"])
    for row, size in enumerate((256, 512)):
        x = np.stack([np.load(root / "inputs" / (r["key"] + ".npz"))[f"x{size}"] for r in records])
        y0 = (0.492, 0.116)[row]
        text(0.051, y0 + 0.14, str(size), 16, center=True)
        for j, (k, label) in enumerate(
            [("qwen", "Qwen 原版"), ("fix", "Texture-Fix"), ("wan21", "Wan 2.1"), ("wan22", "Wan 2.2")]
        ):
            stat = next(
                r for r in stats if r["group"] == "all" and r["model"] == k and int(r["size"]) == size
            )
            y = np.load(root / k / f"recon{size}.npy", mmap_mode="r")[: len(x), :3]
            delta = (y.mean(1, dtype=np.float64) + 1) * 127.5 - x
            folded = delta.reshape(len(x), size // 8, 8, size // 8, 8).mean((0, 1, 3))
            folded -= folded.mean()
            center = 0.181 + j * 0.221
            if row == 0:
                text(center, 0.822, label, 13, center=True)
            ax = fig.add_axes([center - 0.084, y0, 0.168, 0.29])
            im = ax.imshow(folded, vmin=-1.4, vmax=1.4, interpolation="nearest", cmap=cmap)
            ax.set_axis_off()
            text(center, y0 - 0.033, "%.4f" % float(stat["amplitude"]), 13, center=True)
    cb = fig.colorbar(im, cax=fig.add_axes([0.959, 0.22, 0.012, 0.46]), ticks=[-1.4, 0, 1.4])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, length=0, pad=2)
    text(
        0.04,
        0.028,
        "每个格子汇总所有横纵坐标模 8 相同的像素，减去整体亮度偏移。颜色增强仅用于显示系统性误差。",
        10,
        "#516777",
    )
    fig.savefig(root / "phase.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    args = parser.parse_args()
    chart(args.root, args.font)
