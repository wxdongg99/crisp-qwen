"""Build a self-contained local research viewer from verified mask files and tables."""

import argparse
import base64
import json
import math
from pathlib import Path
from statistics import mean
from research.t2i.t2i_lar_check import confirm_steps, N, SEED

from research.t2i.t2i_lar import load_csv, locked
from research.t2i.t2i_templates import support_files
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest


def numeric(row):
    result = {}
    for k, v in row.items():
        if k in {"group", "rule", "part", "feature", "outcome", "mode", "device", "weight"}:
            result[k] = v
        elif v == "":
            result[k] = None
        else:
            require(math.isfinite(float(v)), "Nonfinite measurement")
            result[k] = round(float(v), 8)
    return result


def png(file):
    return base64.b64encode(file.read_bytes()).decode("ascii")


def sensitivity(records, plans):
    q = {(r["group"], r["step"]): r["quality"] for r in records}
    change = {k: q[k, choice["slow_joint"] or 1000] - q[k, 1000] for k, choice in plans.items()}
    return {k: mean(v for g, v in change.items() if g != k) for k in change}


def second_panel(work, plans, seed_stats, g, series):
    output = {}
    for step in confirm_steps(plans[g]):
        path = work / "fresh" / g / str(step)
        rec = read(path / "result.json")
        require(
            rec["weight"] == series[step // 100]["weight"]
            and rec["lock"] == digest(work / "sealed/lock.json")
            and len(rec["rows"]) == N,
            "Wrong confirmation checkpoint",
        )
        samples = []
        for j, r in enumerate(rec["rows"]):
            s = seed_stats[g, step, j]
            file = path / "mask" / g / f"{j:04d}.png"
            require(
                r["seed"] == int(s["seed"]) == SEED + j
                and r["pixels"] == s["pixels"]
                and digest(file) == r["mask_sha"],
                "Wrong confirmation mask",
            )
            samples.append(
                [png(file), float(s["closest_iou"]), float(s["match"]), float(s["area_pct"]), r["valid"]]
            )
        output[step] = samples
    return output


def build(args):
    work = args.work
    lock = read(work / "sealed/lock.json")
    plans = locked(work / "sealed")

    def table(name):
        return [numeric(row) for row in load_csv(work / (name + ".csv"))]

    data = dict(
        choices=plans,
        groups={},
        rules=table("results/rules"),
        associations=table("results/associations"),
        confirm=table("confirm/summary"),
        new=table("confirm/outcomes"),
    )
    traces = table("sealed/signals")
    metrics = table("results/outcomes")
    seed_stats = {
        (r["group"], int(r["step"]), int(r["index"])): r for r in load_csv(work / "confirm/seeds.csv")
    }
    transfer = {g: plans[g] for g in plans if not g.startswith(("grid/", "leather/"))}
    data["without"] = [sensitivity(t, transfer) for t in (metrics, data["new"])]
    for root, part in [(args.sweep, "prior"), (args.transfer, "transfer")]:
        for i, g in enumerate(read(root / "protocol.json")["labels"]):
            key = g.replace("/", "-")
            f = work / "probes" / (key + ".json")
            require(digest(f) == lock["probes"][g], "Changed signal")
            probe = read(f)
            series = [r for r in traces if r["group"] == g]
            out = [r for r in metrics if r["group"] == g]
            support = [png(path) for path in support_files(root, g)]
            require(
                len(series) == 11 and len(out) == 9 and len(support) == probe["images"],
                "Inconsistent panel sizes",
            )
            layers = [
                [[round(x, 6) for x in [m["rank"], *m["p"], *m["lar"]]] for m in r["layers"]]
                for r in probe["rows"]
            ]
            images = []
            for row in out:
                step = int(row["step"])
                t = read(work / "templates" / f"{key}-{step}.json")
                stage = root / "results" / f"main-{i}-{step}"
                stats = root / "stats" / f"main-{i}-{step}.csv"
                require(
                    t["stats"] == digest(stats)
                    and digest(stage / "result.json") == t["source"]
                    and t["weight"] == row["weight"] == series[step // 100]["weight"],
                    "Mixed artifact identities",
                )
                rows = read(stage / "result.json")["rows"]
                samples = []
                for j, (a, b, nearest) in enumerate(zip(rows, load_csv(stats), t["nearest"])):
                    file = stage / "mask" / g / f"{j:04d}.png"
                    require(
                        a["index"] == j
                        and a["seed"] == int(b["seed"]) == 17001 + j
                        and a["mask_sha"] == digest(file)
                        and a["pixels"] == b["pixels"],
                        "Wrong image",
                    )
                    samples.append(
                        [
                            png(file),
                            float(b["closest_iou"]),
                            float(b["match"]),
                            round(float(b["area_pct"]), 5),
                            nearest,
                        ]
                    )
                require(len(samples) == 64, "Missing seed")
                images.append(samples)
                row["shares"] = t["shares"]
            data["groups"][g] = dict(
                part=part,
                signals=series,
                results=out,
                support=support,
                layers=layers,
                images=images,
                fresh=second_panel(work, plans, seed_stats, g, series),
            )
    require(set(data["groups"]) == set(plans), "Missing models")
    body = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "</", "<\\/"
    )
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__PAYLOAD__") == 1, "Viewer template changed")
    atomic_text(args.out, template.replace("__PAYLOAD__", body))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sweep", "transfer", "work", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    build(p.parse_args())
