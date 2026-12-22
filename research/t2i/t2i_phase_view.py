"""Build the offline per-noise LAR / decoded-mask explorer. No model required."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.core.io import atomic_text, read, require
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_view import trimmed, numeric
from research.t2i.t2i_phase_geometry import evidence
from research.t2i.t2i_phase_stats import CHANNELS, SIGMA, TESTS, panel


def png(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def payload(root, work, out):
    d = panel(root)
    sets, receipt = evidence(work, d)
    require(receipt == read(out / "replays.json"), "Changed replay")
    contents = {}
    for mode, groups, steps, y, _, a, _ in sets:
        dense = mode == "dense"
        h = 10 if dense else 100
        cols = d["names"].tolist()
        selected = [[cols.index(f"{k}_{t}") for k in CHANNELS] for t in SIGMA]
        for j, g in enumerate(groups):
            job = next(i for i, z in receipt.items() if z["series"] == mode and z["group"] == g)
            with np.load(work / "data" / job / "maps.npz", allow_pickle=False) as f:
                images = [[png(im) for im in row] for row in f["preview"]]
                ground = png(f["gt"])
                vae = png(f["vae"])
            z = a[j]
            lar = d["dense_features" if dense else "features"][j]
            loss = d["dense_draws"][j].mean(1) if dense else y[j]
            samples = trimmed(lar[:, selected])
            # The frozen base is a spatial control only, no LoRA alignment is defined at step zero.
            contents[mode + "|" + g] = dict(
                name=g,
                mode=mode,
                h=h,
                steps=np.arange(0, 1001, h).tolist(),
                images=images,
                gt=ground,
                vae=vae,
                lar=[None] + samples,
                loss=[None] * (len(images) - len(loss)) + trimmed(loss),
                val=trimmed(z[:, :3].mean(1)),
                train=trimmed(z[:, 3:].mean(1)),
            )
    data = dict(series=contents, channels=CHANNELS, ops=TESTS, times=list(map(int, SIGMA)))
    for key in (
        "alerts",
        "selection",
        "sampled",
        "timings",
        "gaps",
        "signals",
        "spectra",
        "choices",
        "forecasts",
    ):
        rows = csv_rows(out / (key + ".csv"))
        if key in ("timings", "gaps"):
            rows = [
                r
                for r in rows
                if r["panel"] in ("original", "all4", "dense")
                and r["h"] in ("100", "30")
                and r["pct"] == "2"
            ]
        if key == "choices":
            rows = [
                r
                for r in rows
                if r["leave"] == "-1" and r["h"] in ("100", "30") and r["rule"] == "detail2"
            ]
        data[key] = [numeric(r) for r in rows]
    return data


def run(root, work, out, target):
    template = Path(__file__).with_suffix(".html").read_text()
    value = json.dumps(payload(root, work, out), separators=(",", ":"), allow_nan=False)
    atomic_text(target, template.replace("__DATA__", value.replace("</", "<\\/")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "out", "target"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
