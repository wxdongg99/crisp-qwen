"""Metrics shared by native evaluation and batch summaries."""

from crisp_qwen.core.io import require


def aggregate(rows):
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
        for phase in ("selected", "final"):
            scores = {}
            for key in sorted({k for r in rows for k in r[phase]}):
                included = [cat for cat in products if key in by_key[name, cat, seeds[0]][phase]]
                macro = [mean(by_key[name, cat, s][phase][key] for cat in included) for s in seeds]
                scores[key] = dict(categories=len(included), **summarize(macro))
            result[name][phase] = scores
    if "crisp" in names and len(names) == 2:
        candidate = next(k for k in names if k != "crisp")
        delta = {}
        for phase in ("selected", "final"):
            delta[phase] = {}
            for metric, r in result[candidate][phase].items():
                ref = result["crisp"][phase][metric]["per_seed"]
                delta[phase][metric] = dict(
                    categories=r["categories"],
                    **summarize([v - ref[s] for s, v in r["per_seed"].items()]),
                )
        result[f"{candidate} − crisp"] = delta
    return result


def markdown(metrics):
    from crisp_qwen.core.metrics import METRICS

    lines = [
        "单位为 %，差值为百分点。先按品类等权，再报告跨种子均值与样本标准差。单类品类不参加分类。",
        "",
        "|方法|轮次|Top-1|AUROC-I|AP-I|AUROC-P|AP-P|PRO|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, phases in metrics.items():
        for phase, values in phases.items():
            cells = []
            for key in ("accuracy", *METRICS):
                if key not in values:
                    cells.append("—")
                    continue
                x = values[key]
                cells.append(
                    f"{100 * x['mean']:.2f}" + (f" ± {100 * x['sd']:.2f}" if x["sd"] is not None else "")
                )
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
    info = {k: v for k, v in row.items() if k not in ("selected", "final", "epochs")}
    for kind in ("epochs", "selected", "final"):
        info.update({f"{kind}_{k}": v for k, v in row[kind].items()})
    return info
