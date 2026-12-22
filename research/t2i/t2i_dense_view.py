"""Pack verified LAR maps, real masks and counterfactual scores in one offline viewer."""

import argparse
import json
from pathlib import Path
import numpy as np

from research.t2i.t2i_dense_analysis import MODES, layer_grid, records, trace, planned
from research.t2i.t2i_lar import load_csv
from research.t2i.t2i_lar_view import png
from research.t2i.t2i_templates import support_files
from research.t2i.t2i_validation import references
from crisp_qwen.core.io import atomic_text, read, require
from crisp_qwen.core.hashing import digest


def area_buckets(rows, low, high):
    buckets = [0] * 4
    for row in rows:
        pixels = round(row["area_pct"] * 65536 / 100)
        i = int(pixels >= low) + int(pixels >= high) if row["usable"] else 3
        buckets[i] += 1
    return buckets


def pack_grid(rows):
    return {
        str(r["step"]): np.round(layer_grid(r["layers"]) * 1e7).astype(int).ravel().tolist()
        for r in rows
        if r["step"]
    }


def inputs(root, prior, g):
    folder = root / "inputs/panel" if prior else root / "panels" / g.split("/")[0]
    meta, raw, ids = references(folder)
    sizes = {
        k: [int(raw[i].sum()) for i in v["support"]]
        for k, v in meta["groups"].items()
        if k.split("/")[0] == g.split("/")[0]
    }
    return dict(
        sources=sizes[g],
        others=min(min(v) for k, v in sizes.items() if k != g),
        reference=[int(raw[i].sum()) for i in ids[g]],
        examples=[png(f) for f in support_files(root, g)],
    )


def drawings(work, original, g, mode, entry):
    out = {}
    for k, d in records(work, g, mode).items():
        slot = work / "render" / mode / g / k
        receipt = read(slot / "result.json")
        points = []
        if mode == "swap_main" and k.isdecimal():
            idx = read(original / "protocol.json")["labels"].index(g)
            old = read(original / f"results/main-{idx}-{k}/result.json")
            require(
                old["weight"][g] == receipt["model"]["anchors"][int(k == "700")]
                and [x["pixels"] for x in old["rows"]] == [x["pixels"] for x in receipt["rows"]],
                "Historical 64-seed panel differs",
            )
        for r, s in zip(d["rows"], receipt["rows"]):
            f = slot / "mask" / g / ("%04d.png" % r["index"])
            require(
                digest(f) == s["mask_sha"] and r["pixels"] == s["pixels"] and s["seed"] == r["seed"],
                "Mismatched image panel",
            )
            points.append(
                [
                    png(f),
                    s["area"],
                    r["match"],
                    r.get("shape256", r["shape64"]),
                    r["size_only"],
                    round(r["closest_iou"], 4),
                    r["nearest"],
                    r["winners"],
                ]
            )
        require(len(points) == receipt["count"], "Missing images")
        low, high = sorted([min(entry["sources"]), entry["others"]])
        out[k] = dict(
            scaled=d["summary"].get("shape256", d["summary"]["shape64"]),
            masks=points,
            buckets=area_buckets(d["rows"], low, high),
            **d["summary"],
        )
    return out


def build(args):
    work = args.work
    plan = read(work / "plan.json")
    features = [
        {
            k: (v if k in ("group", "kind", "weight") else round(float(v), 9) if v else None)
            for k, v in r.items()
        }
        for r in load_csv(work / "report/features.csv")
    ]
    data = {}
    n = 0
    for idx, case in enumerate(plan["cases"]):
        g = case["group"]
        root = args.sweep if case["prior"] else args.transfer
        t = inputs(root, case["prior"], g)
        t["features"] = {
            k: [r for r in features if r["group"] == g and r["kind"] == k] for k in ["replay", "branch"]
        }
        t["grids"] = dict(
            replay=pack_grid(trace(work, g)),
            branch=pack_grid(read(work / "heldout" / f"{idx}.json")["diagnostics"]),
        )
        for mode in MODES:
            t[mode] = drawings(work, root, g, mode, t)
            n += sum(r["n"] for r in t[mode].values())
        data[g] = t
    require(n == planned(plan)[1], "Wrong denominator")
    template = Path(__file__).with_suffix(".html").read_text()
    study = getattr(args, "warning", None)
    if study:
        from research.t2i.t2i_warning_view import add_study, add_ui

        add_study(data, study)
        template = add_ui(template)
    side = 256 if study or "shape256" in next(iter(data.values()))["main"]["600"] else 64
    template = template.replace("__SIDE__", str(side))
    require(template.count("__DATA__") == 1, "Missing page")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    atomic_text(args.out, template.replace("__DATA__", blob))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "sweep", "transfer", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--warning", type=Path, help="Optional verified full-resolution warning study")
    build(p.parse_args())
