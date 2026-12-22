"""Build a standalone, offline layer and validation-curve explorer."""

import argparse
import json
from pathlib import Path

import numpy as np
from crisp_qwen.core.io import require, atomic_text
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_position import load, locked


def trimmed(values):
    a = np.asarray(values)
    return np.where(np.isfinite(a), np.round(a, 8).astype(object), None).tolist()


def numeric(r):
    def number(value):
        try:
            return float(value) if np.isfinite(float(value)) else None
        except ValueError:
            return value

    return {k: number(v) for k, v in r.items()}


def payload(panel, lock, report):
    data = load(panel)
    choices = locked(panel, lock)

    def table(file):
        return [numeric(row) for row in csv_rows(report / (file + ".csv"))]

    names = data["names"].tolist()
    associations = table("associations")
    require([r["name"] for r in associations] == names, "Wrong effect data")
    effects = [
        {
            k: v
            for k, v in r.items()
            if k
            in (
                "name",
                "naive",
                "level",
                "change",
                "lead",
                "lead_abs",
                "lead_gate",
                "lead_p",
                "lead_signs",
            )
        }
        for r in associations
    ]
    for result, gate in zip(effects, table("eligibility")):
        require(gate["name"] == result["name"], "Mismatched gate")
        result["folds"] = gate["folds"]
    curves = {}
    all_ranges = csv_rows(panel / "ranges.csv")
    early = {r["group"]: numeric(r) for r in csv_rows(panel / "warmup.csv")}
    stable = table("stability")
    trace = table("reference")
    independent = table("new-noise")
    for tag, labels, array, period in [
        ("original", data["groups"], data["features"], 100),
        ("replay", data["dense_groups"], data["dense_features"], 10),
    ]:
        curves[tag] = {}
        for group, x in zip(labels, array):
            ref = [r for r in trace if r["group"] == group and r["panel"] == tag]
            (full,) = [numeric(r) for r in all_ranges if r["group"] == group and r["panel"] == tag]
            (meta,) = [r for r in stable if r["group"] == group and r["panel"] == tag]
            new = [r for r in independent if r["group"] == group] if tag == "original" else []
            require(
                [r["step"] for r in ref] == list(range(200, 1001, period))
                and len(new) == (9 if tag == "original" else 0),
                "Wrong curve extent",
            )
            all_loss = (
                [full["first_loss"]] + [r["loss"] for r in ref]
                if tag == "original"
                else data["dense_draws"][list(labels).index(group)].mean((1, 2)).tolist()
            )
            require(
                len(x) == len(all_loss)
                and (int(np.argmin(all_loss)) + 1) * period == full["minimum_step"],
                "Full minimum differs",
            )
            noise = {}
            for j, sig in enumerate(["875", "625", "375", "125"]):
                prefix = (
                    [early[group][sig]]
                    if tag == "original"
                    else data["dense_draws"][list(labels).index(group), :19, :, j].mean(1).tolist()
                )
                noise[sig] = trimmed(prefix + [row["loss_" + sig] for row in ref])
                require(len(noise[sig]) == len(x), "Missing individual noise levels")
            curves[tag][group] = dict(
                noise=noise,
                stops=choices[tag][group],
                meta=meta,
                full=full,
                step=period,
                loss=trimmed(all_loss),
                ref=ref,
                fresh=[r["fresh"] for r in new],
                x=trimmed(x.T),
            )
    return dict(
        names=names,
        effects=effects,
        curves=curves,
        main=table("original-summary"),
        pruned=table("ablation"),
        audit=table("new-noise-summary"),
        noise=table("noise-control"),
        events=[r for r in table("events") if r["panel"] == "original"],
        recheck=table("recheck"),
        budgets=table("budgets"),
    )


def build(panel, lock, report, out):
    template = Path(__file__).with_suffix(".html").read_text()
    data = payload(panel, lock, report)
    code = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    require(template.count("__BUNDLE__") == 1, "Missing data placeholder")
    atomic_text(out, template.replace("__BUNDLE__", code))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "lock", "report", "out"):
        p.add_argument(name, type=Path)
    build(**vars(p.parse_args()))
