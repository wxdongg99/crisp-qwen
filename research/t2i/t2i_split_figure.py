"""Contact sheet of actual paired masks and their signed differences on the same canvas."""

import argparse
from pathlib import Path

import numpy as np
from crisp_qwen.core.io import read
from research.t2i.t2i_split_render import SEEDS
from research.t2i.t2i_split_score import names, unpack
from research.t2i.t2i_split_view import central

CASES = ("leather/cut", "grid/glue", "capsule/poke", "pcb1/melt")


def examples(root, mode):
    jobs = read(root / "inputs/plan.json")
    first, n = SEEDS[mode]
    for g in CASES:
        job = next(x for x in jobs if x["group"] == g)
        batch = names(job, mode, n)
        effects = [
            row["effects"]
            for name in batch
            for row in read(root / "scores" / (name + ".json"))["rows"]
            if row["arm"] == "A"
        ]
        i = central(effects)
        masks = np.concatenate([unpack(root / "results" / name)[:4] for name in batch], axis=1)[:, i]
        y, x = np.nonzero(masks.any(0))
        w = min(256, max(16, int(np.ceil(1.18 * max(np.ptp(y) + 1, np.ptp(x) + 1)))))
        a, b = [max(0, min(256 - w, (v.min() + v.max() + 1 - w) // 2)) for v in (y, x)]
        yield g, i + first, w, masks[:, a : a + w, b : b + w]


def image(root, mode, dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update(
        {"font.family": ["Noto Sans CJK JP", "sans-serif"], "font.size": 11, "text.color": "#162e3a"}
    )
    fig = plt.figure(figsize=(12, 9.2), dpi=125)
    colors = ["#0d2029", "#f2f6f7", "#ff9954", "#40d7b1"]

    def diff(a, b):
        return np.select([a & b, a, b], [1, 2, 3], 0)

    label = "主组" if mode == "main" else "复核组"
    fig.text(0.032, 0.944, "同一份噪声，换一段 LoRA", size=21, weight="bold")
    fig.text(
        0.032,
        0.904,
        f"{label}  /  数值是高、低噪声阶段各自使用的训练步数。每行选取变化接近中位数的种子，整行使用同一裁剪范围。",
        color="#50616e",
        size=11,
    )
    for i, (g, seed, w, (a, b, c, d)) in enumerate(examples(root, mode)):
        y = 0.694 - i * 0.194
        fig.text(0.032, y + 0.103, g, size=12, weight="bold")
        fig.text(0.032, y + 0.070, "种子 " + str(seed), size=10, color="#53686f")
        fig.text(0.032, y + 0.042, f"视野 {w} × {w}", size=10, color="#53686f")
        for j, m in enumerate((a, c, diff(a, c), d, b, diff(d, b), diff(a, d))):
            dx = 0.18 + 0.115 * j + 0.010 * (j >= 3) + 0.010 * (j >= 6)
            ax = fig.add_axes([dx, y, 0.108, 0.108 * 12 / 9.2])
            ax.imshow(m, cmap=ListedColormap(colors), interpolation="nearest", vmin=0, vmax=3)
            ax.set_axis_off()
            if not i:
                ax.set_title(
                    [
                        "A  300→300",
                        "C  300→800",
                        "换低噪 A→C",
                        "D  800→300",
                        "B  800→800",
                        "换低噪 D→B",
                        "换高噪 A→D",
                    ][j],
                    fontsize=10.4,
                    weight="bold",
                )
    fig.text(0.032, 0.046, "叠图", size=11, weight="bold")
    for j, tag in enumerate(("共同前景", "消失", "新增")):
        x = 0.098 + 0.111 * j
        fig.add_artist(
            plt.Rectangle(
                (x, 0.042),
                0.017,
                0.021,
                transform=fig.transFigure,
                color=colors[j + 1],
                ec="#768c93" if j == 0 else colors[j + 1],
            )
        )
        fig.text(x + 0.024, 0.045, tag, size=10)
    fig.text(
        0.48,
        0.045,
        "高噪声段为前 25 步，低噪声段为后 15 步。未对单张掩膜单独缩放。",
        size=10,
        color="#53686f",
    )
    fig.savefig(dest)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=SEEDS, default="main")
    image(**vars(p.parse_args()))
