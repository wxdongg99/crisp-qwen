"""Metrics shared by native evaluation and batch summaries."""

from crisp_qwen.core.io import require
from crisp_qwen.core.metrics import METRICS, PRIMARY_CLASSIFICATION, CLASSIFICATION_WINDOW


def aggregate(rows, *, classification_primary=None):
    """Average categories within each seed first. Single-class products contribute localization only."""
    from statistics import mean, stdev
    from math import isfinite

    require(rows, "Empty evaluation")
    by_key = {(r["method"], r["category"], r["seed"]): r for r in rows}
    names = list(dict.fromkeys(r["method"] for r in rows))
    products = sorted({r["category"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    require(
        len(rows) == len(by_key) == len(names) * len(products) * len(seeds),
        "Incomplete or duplicate seed/arm panel",
    )
    require(
        classification_primary in (None, PRIMARY_CLASSIFICATION), "Unknown primary classification metric"
    )
    primary = any(r.get("primary") for r in rows) or (
        bool(classification_primary) and any("accuracy" in r["selected"] for r in rows)
    )
    phases = ("primary", "selected", "final") if primary else ("selected", "final")
    if primary:
        for row in rows:
            expected = {PRIMARY_CLASSIFICATION} if "accuracy" in row["selected"] else set()
            require(
                set(row.get("primary", {})) == expected
                and all(0 <= x <= 1 for x in row.get("primary", {}).values()),
                "Primary classification coverage changed",
            )
    for cat in products:
        cols = by_key[names[0], cat, seeds[0]]["selected"].keys()
        require(
            cols
            and all(
                by_key[m, cat, s][table].keys() == cols
                for m in names
                for s in seeds
                for table in ("selected", "final")
            ),
            "Metric coverage changed",
        )

    def summarize(values):
        require(all(isfinite(x) for x in values), "Invalid metric")
        return dict(
            mean=mean(values),
            sd=stdev(values) if len(seeds) > 1 else None,
            per_seed=dict(zip(map(str, seeds), values)),
        )

    result = {}
    for name in names:
        result[name] = {}
        for phase in phases:
            scores = {}
            for key in sorted({k for r in rows for k in r.get(phase, {})}):
                included = [cat for cat in products if key in by_key[name, cat, seeds[0]].get(phase, {})]
                macro = [mean(by_key[name, cat, s][phase][key] for cat in included) for s in seeds]
                scores[key] = dict(categories=len(included), **summarize(macro))
            result[name][phase] = scores
    if "crisp" in names and len(names) == 2:
        candidate = next(k for k in names if k != "crisp")
        delta = {}
        for phase in phases:
            delta[phase] = {}
            for metric, r in result[candidate][phase].items():
                ref = result["crisp"][phase][metric]["per_seed"]
                delta[phase][metric] = dict(
                    categories=r["categories"],
                    **summarize([v - ref[s] for s, v in r["per_seed"].items()]),
                )
        result[f"{candidate} − crisp"] = delta
    return result


def _cell(x):
    return f"{100 * x['mean']:.2f}" + (f" ± {100 * x['sd']:.2f}" if x["sd"] is not None else "")


def markdown(metrics):
    lines = []
    if any("primary" in scores for scores in metrics.values()):
        window = f"{CLASSIFICATION_WINDOW.start}–{CLASSIFICATION_WINDOW[-1]}"
        lines.extend(
            [
                f"分类主指标为第 {window} 轮宏召回均值。每轮对缺陷类等权，再对各轮和各品类等权。单位为 %，差值为百分点。",
                "",
                f"|方法|宏召回（{window} 轮均值）|分类品类数|",
                "|---|---:|---:|",
            ]
        )
        for name, phases in metrics.items():
            value = phases["primary"][PRIMARY_CLASSIFICATION]
            lines.append(f"|{name}|{_cell(value)}|{value['categories']}|")
        lines.extend(["", "补充指标与定位", ""])
    lines += [
        "单位为 %，差值为百分点。先按品类等权，再报告跨种子均值与样本标准差。单类品类不参加分类。",
        "",
        "|方法|轮次|Top-1|AUROC-I|AP-I|AUROC-P|AP-P|PRO|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, phases in metrics.items():
        for phase in ("selected", "final"):
            values = phases[phase]
            cells = []
            for key in ("accuracy", *METRICS):
                if key not in values:
                    cells.append("—")
                    continue
                cells.append(_cell(values[key]))
            lines.append(
                "|" + "|".join([name, "原生选轮" if phase == "selected" else "末轮", *cells]) + "|"
            )
    return "\n".join(lines)


def runtime_id(code):
    """An unrelated dirty file is recorded locally but need not match across machines."""
    if "snapshot" in code:
        return {"snapshot": code["snapshot"]}
    return {name: {k: v for k, v in entry.items() if k != "dirty"} for name, entry in code.items()}


def flat(row):
    info = {k: v for k, v in row.items() if k not in ("selected", "final", "epochs", "primary")}
    for kind in ("epochs", "primary", "selected", "final"):
        info.update({f"{kind}_{k}": v for k, v in row.get(kind, {}).items()})
    return info
