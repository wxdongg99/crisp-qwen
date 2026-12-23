"""Build a self-contained view of actual AdamW gains. Only read post-seal results."""

import argparse
import json
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_bank import TIMES, SEEDS, DENSE
from research.t2i.t2i_gain_select import PRIMARY, validated, samples, window
from research.t2i.t2i_gain_analysis import data, grouped, checked

KEYS = ("seed", "panel", "group")


def payload(root):
    checked(root)
    report = root / "report"
    analysis = root / "analysis"
    info = read(analysis / "audit.json")
    require(
        info["score"] == digest(report / "score.json")
        and all(digest(analysis / f) == v for f, v in info["files"].items()),
        "Changed analysis",
    )
    curves = grouped(data(root / "locked/curve.csv"), KEYS)
    stages = grouped(data(root / "locked/times.csv"), (*KEYS, "step"))
    picks = grouped(data(report / "selected.csv"), KEYS)
    losses = {(x["seed"], x["group"], x["step"]): x for x in data(report / "loss.csv")}
    jobs = {q["group"]: q for q in read(root / "bank/plan.json")}
    output = []
    for (seed, panel, g), rows in curves.items():
        series = []
        step_size, width = {"main": (100, 100), "dense30": (10, 30), "dense50": (10, 50)}[panel]
        job = jobs[g]
        events, _, _ = validated(root, job, int(seed))
        for step in sorted(rows, key=lambda r: r["step"]):
            s = step["step"]
            m = stages[seed, panel, g, s]
            w = window(samples(events, s, width, step_size), len(job["ids"]))
            np.testing.assert_allclose(w["own"].mean(0), [r["own"] for r in m], atol=1e-10)
            require([r["t"] for r in m] == list(TIMES), "Missing time band")
            vals = losses[seed, g, s]
            series.append(
                {
                    **{k: v for k, v in step.items() if k not in KEYS},
                    "t": [
                        dict(
                            own_draws=w["own"][:, j].tolist(),
                            **{
                                k: r[k]
                                for k in (
                                    "own",
                                    "cross",
                                    "ratio",
                                    "sd",
                                    "negative",
                                    "raw",
                                    "x0",
                                    "x1",
                                    "x2",
                                    "x3",
                                )
                            },
                        )
                        for j, r in enumerate(m)
                    ],
                    "loss": vals["mse"],
                    "by_time": [vals[f"t{t}"] for t in TIMES],
                }
            )
        output.append(
            dict(
                seed=seed,
                panel=panel,
                group=g,
                series=series,
                choices={
                    q["method"]: {
                        k: q[k] for k in ("selected", "cost", "alarm", "best", "excess", "minimum")
                    }
                    for q in picks[seed, panel, g]
                },
            )
        )
    require(len(output) == 72, "Wrong panel count")
    return dict(
        runs=output,
        summary=data(report / "summary.csv"),
        noise=data(analysis / "noise.csv"),
        stability=data(analysis / "stability.csv"),
        timing=data(analysis / "timing.csv"),
        times=TIMES,
        seeds=SEEDS,
    )


def figure(d, seed, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "font.size": 10,
            "text.color": "#173646",
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(14.4, 9.5), dpi=124, facecolor="#f7f8f4")
    fig.text(0.049, 0.94, "真实更新的迁移收益，能预告最佳权重吗？", size=22, weight="bold")
    fig.text(
        0.049,
        0.896,
        f"训练种子 {seed}    /    每 10 步检查，回看 30 步    /    上图为事后验证，下图为四组训练噪声的平均归一化收益",
        size=12,
        color="#41616a",
    )
    for i, g in enumerate(DENSE):
        q = next(
            z for z in d["runs"] if z["group"] == g and z["panel"] == "dense30" and z["seed"] == seed
        )
        rows = q["series"]
        x = np.array([r["step"] for r in rows])
        pick = q["choices"][PRIMARY]
        left = 0.065 + 0.49 * (i % 2)
        y = 0.51 - 0.40 * (i // 2)
        fig.text(left, y + 0.31, g, size=13, weight="bold")
        fig.text(
            left + 0.394,
            y + 0.31,
            "选 %d   /   最低 %d   /   超额 %.2f%%" % (pick["selected"], pick["best"], pick["excess"]),
            ha="right",
        )
        for j in range(2):
            ax = fig.add_axes([left, y + (0.146 if not j else 0), 0.397, 0.136], facecolor="white")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(True, alpha=0.18)
            ax.set_xlim(189, 1011)
            ax.axvspan(pick["selected"], pick["cost"], color="#d85d28", alpha=0.18)
            if not j:
                loss = 100 * (np.array([r["loss"] for r in rows]) / pick["minimum"] - 1)
                ax.plot(x, loss, color="#24486b", lw=1.6)
                ax.set_ylabel("超额损失 (%)")
                ax.set_xticks(np.arange(200, 1001, 100), [])
            else:
                ax.axhline(0, color="#789093", lw=0.9)
                ax.set_ylim(-1.08, 1.08)
                ax.set_ylabel("归一化收益")
                for k, c in (("high", "#7951a0"), ("low", "#2581a7")):
                    ax.plot(x, [r[k] for r in rows], color=c, lw=1.3, alpha=0.93)
                alarm = [r["step"] for r in rows if r["votes"] >= 3 and r["batch"] > 0]
                ax.scatter(alarm, [-0.98] * len(alarm), s=14, marker="^", c="#c24b17")
            ax.axvline(pick["selected"], color="#c24b17", lw=1.8)
            ax.axvline(pick["best"], color="#0b8166", lw=1.7, ls="--")
    for x, s, c in (
        (0.054, "橙线   无验证选步", "#c24b17"),
        (0.22, "绿虚线   最低验证损失", "#0b8166"),
        (0.423, "紫线   高噪声", "#7951a0"),
        (0.564, "蓝线   低噪声", "#2581a7"),
        (0.70, "三角   单次预警，需连续两次确认", "#c24b17"),
    ):
        fig.text(x, 0.033, s, size=11, color=c)
    fig.savefig(path)
    plt.close(fig)


def render(root):
    d = payload(root)
    out = root / "ui"
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        figure(d, seed, out / f"gain-{seed}.png")
    content = json.dumps(d, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__GAIN__") == 1, "Missing data slot")
    atomic_text(out / "index.html", template.replace("__GAIN__", content))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
