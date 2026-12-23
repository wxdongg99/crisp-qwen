"""Secondary sensitivity to the units of transfer. Never open validation labels here."""

import argparse
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, write_csv, staged_dir
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_window_select import alarm
from research.t2i.t2i_window_controls import reduced, control_key


def changes(events, n):
    """Arithmetic MSE reductions and log ratios over identical excluded sources."""
    steps = []
    absolute = []
    log = []
    for event in events:
        ids = sorted(set(range(n)) - set(event["used"]))
        if not ids:
            continue
        before, after = [np.asarray(event[k])[:, ids, :] for k in ("before", "after")]
        require(
            np.isfinite([before, after]).all() and np.minimum(before, after).min() > 0, "Bad paired probe"
        )
        steps.append(event["step"])
        absolute.append((before - after).mean())
        log.append(np.log(before / after).mean())
    return {
        name: (np.asarray(steps), np.asarray(values))
        for name, values in [("absolute", absolute), ("log", log)]
    }


def freeze(root, source):
    control = control_key(root)
    receipts = read(root / "locked/receipts.json")
    series = {}
    for key, r in receipts.items():
        folder = source / "observations" / key
        path = folder / "signals.json"
        require(
            digest(folder / "done.json") == r["receipt"]
            and read(folder / "done.json")["files"]["signals.json"] == digest(path),
            "Changed source",
        )
        raw = read(path)
        series[key] = changes(raw["signals"], len(raw["ids"]))
    weights = read(root / "weights.json")
    rows = []
    for q in csv_rows(root / "locked/decisions.csv"):
        if q["method"] != "rank_only":
            continue
        tag = q["seed"] + "-" + q["index"]
        gap, w = int(q["grid"]), int(q["width"])
        for scale, values in series[tag].items():
            windows = list(reduced(values, gap, w))
            for method in ("Q1", "Q2"):
                if method == "Q2" and len(series) == 56 and gap == 100 and w == 50:
                    continue
                for label, delay in (("", 0), ("rank_", int(q["gate"]) if q["gate"] else None)):
                    s, cost, hit, _, _ = alarm(windows, method, delay, confirm_gap=gap)
                    rows.append(
                        dict(
                            seed=q["seed"],
                            group=q["group"],
                            grid=gap,
                            width=w,
                            scale=scale,
                            method=label + method,
                            selected=s,
                            cost=cost,
                            trigger=int(hit),
                            weight=weights[tag][str(s)],
                        )
                    )
    with staged_dir(root / "units") as dest:
        write_csv(dest / "decisions.csv", rows)
        atomic_json(
            dest / "seal.json",
            dict(
                parent=control,
                code=digest(Path(__file__)),
                rows=len(rows),
                choices=digest(dest / "decisions.csv"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    freeze(**vars(p.parse_args()))
