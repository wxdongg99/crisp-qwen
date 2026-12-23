"""Compare separately sealed finite-step trials, including the repeated-gradient controls."""

import argparse
from pathlib import Path
import numpy as np
from crisp_qwen.core.io import read, require, write_csv, atomic_json
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_gradient_select import LEVELS
from research.t2i.t2i_gradient_score import verify


def check(root, small):
    verify(root)
    for path in (root, small):
        r = read(path / "report/score.json")
        require(
            r["seal"] == digest(path / "locked/lock.json")
            and all(digest(path / "report" / k) == v for k, v in r["files"].items()),
            "Broken score receipt",
        )
    for f in ("bank/tasks.json", "report/loss.csv"):
        require(digest(root / f) == digest(small / f), "Different panel")
    output = []
    for job in read(root / "bank/tasks.json"):
        for step in job["weights"]:
            key = f"raw/{job['index']}/{step}"
            a, b = [read(p / key / "done.json") for p in (root, small)]
            require(
                a["device"] == b["device"]
                and a["spec"]["weight"] == b["spec"]["weight"]
                and a["spec"]["delta"] == 0.05
                and b["spec"]["delta"] == 0.005,
                "Unpaired weights or devices",
            )
            files = [p / key / "data.npz" for p in (root, small)]
            require(all(digest(f) == rec["sha"] for f, rec in zip(files, (a, b))), "Changed raw probe")
            with np.load(files[0]) as x, np.load(files[1]) as y:
                diff = np.abs(x["gram"] - y["gram"])
                base = np.abs(x["trial"][:, :, 0] - y["trial"][:, :, 0])
                output.append(
                    dict(
                        group=job["group"],
                        dense=job["dense"],
                        step=step,
                        gram_max=diff.max(),
                        loss_max=base.max(),
                        device=a["device"],
                    )
                )
    return output


def dose(root, small):
    for path in (root, small):
        pairs = csv_rows(path / "report/finite.csv")
        for panel in ("original", "dense"):
            for t in LEVELS:
                sub = [
                    r
                    for r in pairs
                    if r["panel"] == panel and int(r["t"]) == t and int(r["step"]) in (200, 500, 800)
                ]
                for step in sorted({float(r["delta"]) for r in sub}, reverse=True):
                    items = [r for r in sub if float(r["delta"]) == step]
                    n = sum(int(r["n"]) for r in items)
                    require(len(items) == (84 if panel == "original" else 12), "Missing finite control")
                    yield dict(
                        panel=panel,
                        t=t,
                        delta=step,
                        edges=n,
                        **{
                            k: sum(int(r[k]) for r in items) / n
                            for k in ("self_better", "other_better", "matches")
                        },
                        **{k: np.mean([float(r[k]) for r in items]) for k in ("predicted", "observed")},
                    )


def combine(root, small):
    output = root / "comparison"
    output.mkdir(exist_ok=True)
    control = check(root, small)
    write_csv(output / "controls.csv", control)
    write_csv(output / "dose.csv", list(dose(root, small)))
    bench = read(root / "checks/cost.json")
    write_csv(
        output / "cost.csv",
        [
            dict(
                group=r["group"],
                device=bench["device"],
                n=r["n"],
                **{k: np.median(r[k]) for k in ("base", "normal", "fast", "pct100", "pct10", "pct200")},
            )
            for r in bench["results"]
        ],
    )
    atomic_json(
        output / "audit.json",
        dict(
            weights=len(control),
            gram_exact=sum(int(x["gram_max"] == 0) for x in control),
            loss_exact=sum(int(x["loss_max"] == 0) for x in control),
            primary=digest(root / "locked/lock.json"),
            diagnostic=digest(small / "locked/lock.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("small", type=Path)
    combine(**vars(p.parse_args()))
