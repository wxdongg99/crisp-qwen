"""Join warning controls to an offline dense page; never interpolate unmeasured masks."""

from pathlib import Path
import numpy as np

from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_warning_audit import check_lock
from crisp_qwen.core.io import require
from crisp_qwen.core.hashing import digest


def numbers(row):
    return {
        k: (v if k in ("group", "rule", "mode", "weight") else None if v == "" else round(float(v), 10))
        for k, v in row.items()
    }


def attach(stages, decisions):
    views = {}
    for r in stages:
        slot = views.setdefault(r["group"], {}).setdefault(r["mode"], {})
        step = int(r["step"])
        require(step not in slot, "Duplicate mask stage")
        slot[step] = dict(r)
    for d in decisions:
        step = int(d["step"])
        r = views[d["group"]][d["mode"]][step]
        require(d["target"] == step + 10 and d["rule"] not in r, "Duplicate or misaligned alert")
        r[d["rule"]] = {k: d[k] for k in ("score", "alert", "cutoff")}
        for k in ("onset", "joint", "strict", "material", "target"):
            require(k not in r or r[k] == d[k], "Conflicting event labels")
            r[k] = d[k]
    return views


def verified_decisions(rows, locked):
    require(
        len(rows) == len(locked)
        and all(all(p[k] == v for k, v in q.items()) for p, q in zip(rows, locked)),
        "Different warning records",
    )
    return [numbers(d) for d in rows]


def add_study(data, study):
    pairs = study / "canvas"
    check_lock(pairs, study / "locked")
    events = verified_decisions(
        load_csv(study / "report/decisions.csv"), load_csv(study / "locked/predictions.csv")
    )
    attached = attach([numbers(r) for r in load_csv(study / "report/stages.csv")], events)
    for row in load_csv(study / "stability/deletions.csv"):
        d = attached[row["group"]][row["mode"]][int(row["step"])]
        for t in ("strict", "onset"):
            require(int(row[t]) == d[t], "Changed sensitivity analysis")
            d[t + "_changes"] = int(row[t + "_changes"])
    require(set(data) == set(attached), "Wrong warning cohort")
    for g, v in data.items():
        v["warning"] = attached[g]
        for mode, slots in v["warning"].items():
            stages = v["features"]["branch" if mode == "branch" else "replay"]
            for s, r in slots.items():
                h = next(a for a in stages if a["step"] == s)
                require(
                    h["weight"] == r["weight"] and abs(h["loss"] - r["loss"]) < 1e-8,
                    "Different validation trace",
                )
    seen = set()
    for record in load_csv(pairs / "series.csv"):
        g, mode, s = (record[k] for k in ("group", "mode", "step"))
        side = int(record["side"])
        item = data[g][mode][s]
        file = pairs / record["file"]
        require(side == 256 and digest(file) == record["sha"], "Unverified full-resolution matrix")
        with np.load(file, allow_pickle=False) as z:
            y = z["match"]
        require(
            len(y) == len(item["masks"])
            and abs(y.mean() - float(record["match"])) < 1e-9
            and int(record["seed"]) == item["seed"],
            "Changed seeds",
        )
        if s.isdecimal() and int(s) in attached[g].get(mode, {}):
            d = attached[g][mode][int(s)]
            require(
                d["weight"] == record["weight"]
                and abs(d["match"] - y.mean()) < 1.0e-8
                and abs(d["diversity"] - float(record["diversity"])) < 1.0e-8,
                "Incorrect overlay",
            )
        item["scaled"] = float(y.mean())
        item["diversity"] = float(record["diversity"])
        for slot, x in zip(item["masks"], y):
            slot[3] = float(x)
        seen.add((g, mode, s))
    require(
        len(seen)
        == sum(
            len(d[m]) for d in data.values() for m in ("main", "check", "branch", "swap", "swap_main")
        ),
        "Incomplete canvas overlay",
    )


def add_ui(template):
    html = Path(__file__).with_suffix(".html").read_text()
    ui, js = html.split("<!-- binding -->")
    new = template.replace("<!-- warning -->", ui).replace("/* warning script */", js)
    return (
        new.replace("2026 · 12 · 21", "2026 · 12 · 22")
        .replace("第 600 到 700 步，究竟变了什么？", "形状越来越像，多样性会下降吗？")
        .replace('href="#layer">分层 LAR', 'href="#layer">分层 LAR 与预警')
        .replace("report/features.csv", "report/stages.csv")
        .replace("report/scores.csv", "canvas/series.csv")
        .replace("report/paired.csv", "report/decisions.csv")
        .replace("report/lead.csv", "report/layers.csv")
        .replace(">配对差异</a>", ">预警明细</a>")
        .replace(">生成质量</a>", ">形状与多样性</a>")
    )
