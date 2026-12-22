"""Create an offline view of forecasts and confirmed two-sided turns from existing samples."""

import argparse
import json
from pathlib import Path
import numpy as np
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_lar_view import png
from research.t2i.t2i_trends import WIDTHS
from research.t2i.t2i_diversity import WINDOWS
from research.t2i.t2i_warning import RULES
from crisp_qwen.core.io import atomic_text, read, require
from crisp_qwen.core.hashing import digest


def check_decisions(rows):
    paired = {}
    for row in rows:
        key = row["group"], row["step"]
        bucket = paired.setdefault(key, {})
        require(row["window"] not in bucket, "Repeated date")
        bucket[row["window"]] = row["onset"]
    require(
        paired and all(set(d) == set(WIDTHS) and len(set(d.values())) == 1 for d in paired.values()),
        "Unpaired decision dates",
    )


def numeric(row):
    return {
        k: v
        if k in ("group", "mode", "rule", "vote", "design", "weight")
        else (round(float(v), 10) if v != "" else None)
        for k, v in row.items()
    }


def read_forecasts(work):
    hashes = read(work / "locked/lock.json")
    src = work / "locked/predictions.csv"
    require(hashes["predictions"] == digest(src), "Forecasts changed")
    old = load_csv(src)
    scored = load_csv(work / "report/decisions.csv")
    require(
        len(old) == len(scored)
        and all(all(a[k] == v for k, v in b.items()) for a, b in zip(scored, old)),
        "Different score origins",
    )
    decisions = []
    for kind, path in [("trend", scored), ("vote", load_csv(work / "stability/alerts.csv"))]:
        for row in path:
            if kind == "trend" and row["design"] != "common":
                continue
            v = numeric(row)
            if v["step"] < WINDOWS[v["mode"]][6]:
                continue
            v["strategy"] = v.get("vote", "trend")
            decisions.append(v)
    for mode in WINDOWS:
        for rule in RULES:
            for strategy in ["trend", "majority", "all"]:
                panel = [
                    r
                    for r in decisions
                    if r["mode"] == mode and r["rule"] == rule and r["strategy"] == strategy
                ]
                check_decisions(panel)
                require(len(panel) == (len(WINDOWS[mode]) - 7) * 4 * 3, "Missing decision")
    return decisions


def panel_rows(source, dense, work):
    stages = source / "report/stages.csv"
    require(read(work / "report/evidence.json")["stages"] == digest(stages), "Changed observations")
    matrices = {(r["group"], r["mode"], r["step"]): r for r in load_csv(source / "canvas/series.csv")}
    data = {}
    for row in load_csv(stages):
        g, m, s = row["group"], row["mode"], row["step"]
        f = dense / "render" / m / g / s
        meta = read(f / "result.json")
        item = matrices[g, m, s]
        file = source / "canvas" / item["file"]
        require(
            digest(file) == item["sha"]
            and int(item["side"]) == 256
            and item["weight"] == row["weight"] == meta["model"]["sha"],
            "Mismatched mask stage",
        )
        with np.load(file, allow_pickle=False) as z:
            hits = z["match"]
        images = []
        for j, r in enumerate(meta["rows"]):
            path = f / "mask" / g / f"{j:04d}.png"
            require(
                digest(path) == r["mask_sha"] and r["index"] == j and r["seed"] == meta["seed"] + j,
                "Seed mismatch",
            )
            images.append([png(path), float(hits[j]), r["area"], r["valid"]])
        require(
            len(images) == len(hits) == int(row["n"]) and abs(hits.mean() - float(row["match"])) < 1.0e-8,
            "Missing or mismatched draws",
        )
        data.setdefault(g, {}).setdefault(m, []).append(
            dict(numeric(row), seed=meta["seed"], images=images)
        )
    for v in data.values():
        for mode, steps in WINDOWS.items():
            require([r["step"] for r in v[mode]] == steps, "Timeline changed")
    return data


def build(source, dense, work, out):
    panels = panel_rows(source, dense, work)
    turns = [numeric(x) for x in load_csv(work / "stability/uncertainty.csv")]
    for r in turns:
        require(r["known"] == r["step"] + r["window"], "Incorrect delay")
    obj = dict(panels=panels, decisions=read_forecasts(work), turns=turns)
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__PAYLOAD__") == 1, "Missing interface")
    atomic_text(
        out,
        template.replace(
            "__PAYLOAD__", json.dumps(obj, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "dense", "work", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    build(**vars(p.parse_args()))
