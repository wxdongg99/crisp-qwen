"""Self-contained trajectories and printable summaries for the accumulation study."""

import argparse
import json
from pathlib import Path
import numpy as np
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_text, read, require
from research.t2i.t2i_gain_analysis import data, grouped
from research.t2i.t2i_window_analysis import checked
from research.t2i.t2i_window_select import PRIMARY
from research.t2i.t2i_window_controls import redraws, reduced

NAMES = {
    "fixed500": "固定 500",
    "LAR_current": "分层 LAR · 重算",
    "LAR_prior": "分层 LAR · 沿用旧步数",
    "prior_joint": "旧版联合规则",
    "rank_only": "有效秩首次稳定",
    "Q1": "Q1 · 累计收益",
    "Q2": "Q2 · 信噪比",
    "Q3": "Q3 · 更新方向",
    "rank_Q1": "秩稳定 → Q1",
    "rank_Q2": "秩稳定 → Q2",
    "rank_Q3": "秩稳定 → Q3",
    "joint": "Q2 与 Q3 同时触发",
    "rank_joint": "秩稳定 → Q2 与 Q3",
    "warm_Q2": "固定预热 300 → Q2",
    "carry_Q2": "秩稳定时保留旧窗口",
    "balanced": "模板等权对数收益",
    "short_rank_Q2": "50 步间隔测秩 → Q2",
    "tight_rank_Q2": "严格秩门槛 → Q2",
    "loose_rank_Q2": "宽松秩门槛 → Q2",
    "hold50_rank_Q2": "秩稳定 → Q2 隔 50 步确认",
    "disjoint_rank_Q2": "秩稳定 → Q2 隔整窗确认",
    "every10_Q2": "每 10 步抽测 → Q2",
    "every50_Q2": "每 50 步抽测 → Q2",
    "one10_Q2": "每 10 步抽一项 → Q2",
    "rank_one10_Q2": "秩稳定 → 每 10 步抽一项",
    "zero_rank_Q2": "秩稳定 → Q2 阈值 0",
    "weak_rank_Q2": "秩稳定 → Q2 阈值 0.2",
    **{f"t{t}": f"仅 t={t} 收益" for t in (875, 625, 375, 125)},
}
FIELDS = (
    "step",
    "rank",
    "n",
    "total",
    "gain",
    "snr",
    "cos",
    "balanced",
    "positive",
    "own",
    "movement",
    "t875",
    "t625",
    "t375",
    "t125",
)
CHOICE = ("selected", "cost", "excess", "alarm", "first", "eligible", "gate")


def clean(v):
    if v == "":
        return None
    if type(v) is float:
        return int(v) if v.is_integer() else round(v, 9)
    return v


def pack(r, columns):
    return {k: clean(r[k]) for k in columns}


def panels(root, out, online):
    checked(root, out)
    folder = root / "analysis"
    audit = read(folder / "audit.json")
    require(
        audit["score"] == digest(out / "score.json")
        and all(digest(folder / k) == v for k, v in audit["files"].items()),
        "Changed plots",
    )
    loss = {(q["seed"], q["group"], q["step"]): q["mse"] for q in data(out / "loss.csv")}
    rows = grouped(data(root / "locked/signals.csv"), ("seed", "grid", "width", "group"))
    picks = grouped(data(out / "selected.csv"), ("seed", "grid", "width", "group"))
    gates = grouped(data(folder / "bounds.csv"), ("seed", "grid", "width", "group"))
    transfers = grouped(data(folder / "accounting.csv"), ("seed", "width", "group")) if online else {}
    forecasts = grouped(data(folder / "forecast.csv"), ("seed", "grid", "width"))
    missing = grouped(data(folder / "dependence.csv"), ("seed", "group")) if online else {}
    norms = {(q["seed"], q["group"], q["step"]): q["norm"] for q in data(root / "locked/rank.csv")}
    lar = {(q["seed"], q["group"]): q for q in data(root / "lar.csv")}
    sparse = {}
    if online:
        for tag, row in read(root / "locked/receipts.json").items():
            d = root / "observations" / tag
            sig = d / "signals.json"
            require(
                digest(d / "done.json") == row["receipt"]
                and digest(sig) == read(d / "done.json")["files"]["signals.json"],
                "Changed probe values",
            )
            raw = read(sig)
            _, sparse[raw["seed"], raw["group"]] = redraws(raw["signals"], len(raw["ids"]))
    out_rows = []
    for (seed, grid, width), keys in grouped(
        data(folder / "limits.csv"), ("seed", "grid", "width")
    ).items():
        cases = []
        for case, values in rows.items():
            if case[:3] != (seed, grid, width):
                continue
            g = case[-1]
            methods = {q["method"]: pack(q, CHOICE) for q in picks[case] if q["method"] in NAMES}
            timing = gates[case][0]
            history = [dict(**pack(q, FIELDS), loss=clean(loss[seed, g, q["step"]])) for q in values]
            samples = {
                mode: {z["step"]: z for z in reduced(series, int(grid), int(width))}
                for mode, series in sparse.get((seed, g), {}).items()
            }
            for point in history:
                step = point["step"]
                point["norm"] = clean(norms[seed, g, step])
                point["prob"] = clean(lar[seed, g].get(f"p{step}", ""))
                for mode, by in samples.items():
                    point[mode] = clean(by.get(step, {}).get("snr"))
                    point[mode + "_n"] = by.get(step, {}).get("n", 0)
            blocks = [
                pack(q, ("step", "direct", "transfer", "net"))
                for q in transfers.get((seed, width, g), [])
            ]
            record = missing.get((seed, g), [None])[0]
            detail = pack(record, ("observed", "missing", "lag1")) if record else None
            cases.append(
                dict(
                    group=g,
                    points=history,
                    methods=methods,
                    templates=clean(values[0]["sources"]),
                    gate=clean(timing["gate"]) if timing["opened"] else None,
                    best=clean(timing["best"]),
                    blocks=blocks,
                    detail=detail,
                )
            )
        lead = [
            pack(q, ("metric", "target", "raw", "adjusted"))
            for q in forecasts[seed, grid, width]
            if q["horizon"] == 100 and q["metric"] in ("gain", "snr", "cos", "rank")
        ]
        out_rows.append(
            dict(
                online=online,
                seed=int(seed),
                grid=int(grid),
                width=int(width),
                cases=cases,
                limits=pack(
                    keys[0],
                    ("best_before", "best_before_full", "gate_within5", "one_within5", "two_within5"),
                ),
                lead=lead,
            )
        )
    require(
        len(out_rows) == 12
        and all(len(x["cases"]) == (4 if online or x["grid"] == 10 else 28) for x in out_rows),
        "Panel missing",
    )
    return out_rows


def print_plot(rows, online, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk = next(
        (
            f.name
            for f in font_manager.fontManager.ttflist
            if "Noto Sans CJK" in f.name or "Source Han Sans" in f.name
        ),
        None,
    )
    require(cjk, "Install a CJK font to build the printable plots")
    plt.rcParams.update(
        {
            "font.family": cjk,
            "font.size": 10.5,
            "axes.unicode_minus": False,
            "text.color": "#162f39",
            "axes.labelcolor": "#36525e",
            "xtick.color": "#48626a",
            "ytick.color": "#273f48",
        }
    )
    methods = [
        ("fixed500", 100),
        ("LAR_current", 100),
        ("rank_only", 100),
        ("Q1", 100),
        ("Q2", 100),
        ("Q3", 100),
        (PRIMARY, 50 if online else 100),
        (PRIMARY, 100),
        (PRIMARY, 200),
    ]
    if not online:
        methods.pop(6)
    grid = 10 if online else 100
    title = "逐步采集  ·  4 类，候选间隔 10 步" if online else "历史双种子  ·  28 类，候选间隔 100 步"
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.6), sharey=True)
    fig.subplots_adjust(top=0.78, left=0.192, right=0.97, bottom=0.17, wspace=0.10)
    fig.text(0.031, 0.921, title, fontsize=19, weight="bold")
    fig.text(
        0.032,
        0.85,
        "横轴为相对各类最低验证损失的平均超额，越低越好。括号内为超额不超过 5% 的类别数。",
        fontsize=12,
    )
    top = 0
    for ax, seed in zip(axes, sorted({p["seed"] for p in rows})):
        bars = []
        for m, w in methods:
            pop = next(p["cases"] for p in rows if (p["seed"], p["grid"], p["width"]) == (seed, grid, w))
            e = np.array([q["methods"][m]["excess"] for q in pop])
            bars.append((NAMES[m] + (f" · {w}" if m == PRIMARY else ""), e.mean(), np.sum(e <= 5)))
        y = np.arange(len(bars))
        ax.barh(
            y,
            [b[1] for b in bars],
            height=0.58,
            color=[
                "#148477" if k == "fixed500" else "#c15a32" if k == PRIMARY else "#7893a3"
                for k, _ in methods
            ],
        )
        top = max(top, max(b[1] for b in bars))
        for i, (_, v, n) in enumerate(bars):
            ax.annotate(
                f"{v:.2f}%  ({n})",
                (v, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
            )
        ax.set_yticks(y, [b[0] for b in bars])
        ax.set_title(f"训练种子 {seed}", loc="left", weight="bold", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e5ecec")
        ax.axvline(2, linestyle="--", linewidth=1.3, color="#38594e")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlim(0, top * 1.40)
    fig.text(
        0.031,
        0.052,
        "虚线为 2% 目标。Q1–Q3 单项均取 100 步窗口。"
        + (
            "每类 1,000 次实际更新，四类仅用于复核。"
            if online
            else "历史 24 类每 50 步仅抽测一次，无法报告全体 50 步信噪比。"
        ),
        fontsize=10.5,
        color="#405c66",
    )
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def phase_plot(panels, root, out):
    """Aligned trajectories across the two seeds. Validation is deliberately blank before step 200."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from research.t2i.t2i_gain_bank import DENSE

    stages = grouped(data(root / "locked/rank.csv"), ("seed", "group"))
    updates = grouped(data(root / "analysis/updates.csv"), ("seed", "group"))
    tracks = {
        (p["seed"], c["group"]): c
        for p in panels
        if p["grid"] == 10 and p["width"] == 100
        for c in p["cases"]
    }
    fig, axes = plt.subplots(4, 3, figsize=(14.8, 9.8))
    fig.subplots_adjust(left=0.089, right=0.978, bottom=0.095, top=0.81, wspace=0.20, hspace=0.48)
    fig.text(0.034, 0.944, "先等秩稳定，是否错过了近优区间？", weight="bold", fontsize=20)
    fig.text(
        0.034,
        0.895,
        "每个点对应十步候选。收益用真实逐步更新累计，验证只在选步封存后打分。三列横轴均为训练步数。",
        color="#49636c",
        fontsize=12,
    )
    palette = ["#057b70", "#bd521d"]
    handles = [
        Line2D([], [], label=f"种子 {s}", color=c, lw=2)
        for s, c in zip(sorted({k[0] for k in tracks}), palette)
    ]
    handles += [
        Line2D(
            [],
            [],
            label=label,
            color="#264251",
            marker=m,
            linestyle="none",
            markersize=8,
            markerfacecolor="white" if m == "D" else "#264251",
        )
        for m, label in [
            ("^", "秩首次稳定"),
            ("o", "主规则选中"),
            ("*", "事后最低"),
            ("D", "不等秩稳定的 Q2"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.94),
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    for ax, text in zip(axes[0], ["LoRA 平均有效秩", "100 步信噪比", "相对最低验证损失的超额（%）"]):
        ax.set_title(text, fontweight="bold", fontsize=13, pad=11)
    for row, g in enumerate(DENSE):
        a, b, c = axes[row]
        a.set_ylabel(g, weight="bold", fontsize=12)
        b.axhline(0.10, linestyle="--", color="#697983", lw=1)
        c.axhspan(0, 5, color="#d9efe6", alpha=0.95)
        for (seed, _), color in zip(sorted(k for k in tracks if k[1] == g), palette):
            r = tracks[seed, g]
            q = r["methods"][PRIMARY]
            raw = stages[seed, g]
            a.plot([p["step"] for p in raw], [p["rank"] for p in raw], color=color, linewidth=1.5)
            rank = {p["step"]: p["rank"] for p in raw}
            if r["gate"] is not None:
                a.scatter(
                    r["gate"], rank[r["gate"]], marker="^", color=color, edgecolor="white", s=82, zorder=3
                )
            x = np.array([p["step"] for p in r["points"]])
            loss = np.array([p["loss"] for p in r["points"]])
            y = 100 * (loss / loss.min() - 1)
            gain = np.array([p["gain"] if p["gain"] != "" else np.nan for p in updates[seed, g]])
            horizons = np.arange(100, 1001, 10)
            windows = np.stack([gain[s - 100 : s] for s in horizons])
            z = np.nanmean(windows, axis=1) / np.nanstd(windows, axis=1, ddof=1)
            np.testing.assert_allclose(z[10:], [p["snr"] for p in r["points"]], atol=1e-8)
            b.plot(horizons, z, color=color, linewidth=1.5)
            c.plot(x, y, color=color, linewidth=1.4, alpha=0.93)
            step = q["selected"]
            other = r["methods"]["Q2"]["selected"]
            for ax, t, v in ((b, horizons, z), (c, x, y)):
                ax.scatter(
                    other,
                    v[t == other][0],
                    marker="D",
                    facecolors="white",
                    edgecolors=color,
                    linewidths=1.8,
                    s=39,
                    zorder=4,
                )
                ax.scatter(
                    step, v[t == step][0], color=color, marker="o" if q["alarm"] else "x", s=49, zorder=4
                )
            c.scatter(
                x[y.argmin()],
                0,
                marker="*",
                color=color,
                s=115,
                zorder=6,
                edgecolor="white",
                linewidth=0.5,
            )
        for ax in (a, b, c):
            ax.set_xlim(0, 1035)
            ax.set_xticks(np.arange(0, 1001, 200))
            ax.grid(True, color="#e6eced", lw=0.9)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=2, labelsize=9)
        c.set_ylim(bottom=-max(0.9, c.get_ylim()[1] * 0.05))
    fig.text(
        0.035,
        0.024,
        "虚线为信噪比阈值 0.10，浅绿区域表示验证损失在本类最低值的 5% 内。主规则需要在秩稳定后累计 100 步，并在两个连续检查点触发。",
        fontsize=11,
        color="#405c66",
    )
    fig.savefig(out, facecolor="white", dpi=150)
    plt.close(fig)


def build(root, dest, offline_only=False):
    dest.mkdir(parents=True, exist_ok=True)
    cohorts = panels(root / "offline", root / "offline/final", False)
    print_plot(cohorts, False, dest / "windows-28.png")
    if not offline_only:
        fresh = panels(root, root / "report", True)
        print_plot(fresh, True, dest / "windows-4.png")
        phase_plot(fresh, root, dest / "phases.png")
        cohorts += fresh
    body = json.dumps(
        dict(panels=cohorts, names=NAMES), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__DATA__") == 1, "Broken template")
    atomic_text(dest / "index.html", html.replace("__DATA__", body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--offline-only", action="store_true")
    build(**vars(p.parse_args()))
