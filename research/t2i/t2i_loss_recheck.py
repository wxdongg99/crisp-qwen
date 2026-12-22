"""Audit locked decisions under held-out Gaussian noise without changing the validation images."""

import argparse
from itertools import combinations
from pathlib import Path
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, atomic_json, write_csv
from research.t2i.t2i_loss_draws import SEEDS
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_loss_position import STEPS, assess, load, locked
from research.t2i.t2i_loss_signals import test_panel, TESTS


def replay(panel, folder, groups):
    """Cross-check every score against the weight used for the original frozen decision."""
    hashes = {(r["group"], int(r["step"])): r["weight"] for r in csv_rows(panel / "validation.csv")}
    data = []
    receipt = {}
    for g in groups:
        file = folder / (g.replace("/", "-") + ".json")
        r = read(file)
        require(
            r["group"] == g and r["seeds"] == list(SEEDS) and len(set(r["ids"])) == 3, "Different inputs"
        )
        require(
            [v["step"] for v in r["results"]] == STEPS.tolist()
            and all(v["weight"] == hashes[g, v["step"]] for v in r["results"]),
            "Wrong step or adapter",
        )
        data.append([v["loss"] for v in r["results"]])
        receipt[g] = digest(file)
    data = np.array(data)
    require(
        data.shape == (len(groups), len(STEPS), len(SEEDS), 3, 4)
        and np.isfinite(data).all()
        and (data > 0).all(),
        "Bad replay matrix",
    )
    return data, receipt


def noise_folds(tensor, groups):
    rows = []
    for i, g in enumerate(groups):
        for j, seed in enumerate(SEEDS):
            one = tensor[i, :, j].mean(1)
            held = np.delete(tensor[i], j, axis=1).mean((1, 2, 3))
            emitted = [("high", one[:, 0]), ("all", one.mean(1))]
            for k, curve in emitted:
                pick = int(curve.argmin())
                rows.append(
                    dict(
                        group=g,
                        seed=seed,
                        method=k,
                        selected=STEPS[pick],
                        same=STEPS[one.mean(1).argmin()],
                        other=STEPS[held.argmin()],
                        excess_pct=100 * (held[pick] / held.min() - 1),
                    )
                )
    return rows


def budgets(scores, groups):
    """Average all same-size, disjoint draw splits inside each defect before comparing budgets."""
    rows = []
    for g, y in zip(groups, scores.mean(4)):
        for hold_images in (False, True):
            for k in (0, 1, 2, 3):
                regret = []
                errors = []
                exact = []
                for held in range(len(SEEDS)):
                    available = [j for j in range(len(SEEDS)) if j != held]
                    for subset in combinations(available, k):
                        for left_out in range(3) if hold_images else [None]:
                            train = y[:, list(subset)]
                            test = y[:, held]
                            if hold_images:
                                train = np.delete(train, left_out, axis=2)
                                test = test[:, left_out]
                            else:
                                test = test.mean(1)
                            idx = (
                                train.mean((1, 2)).argmin() if k else int(np.flatnonzero(STEPS == 500)[0])
                            )
                            regret.append(100 * (test[idx] / test.min() - 1.0))
                            errors.append(abs(int(STEPS[idx] - STEPS[test.argmin()])))
                            exact.append(int(idx == test.argmin()))
                rows.append(
                    dict(
                        group=g,
                        held_out="noise_and_image" if hold_images else "noise",
                        seeds=k,
                        splits=len(regret),
                        excess_pct=np.mean(regret),
                        mae=np.mean(errors),
                        hit_pct=100 * np.mean(exact),
                    )
                )
    return rows


def run(panel, decisions, repeated, output):
    data = load(panel)
    groups = data["groups"]
    calls = locked(panel, decisions)["original"]
    scores, receipt = replay(panel, repeated, groups)
    reference = data["draws"].mean(2)
    old = scores[:, :, 0].mean(2)
    independent = scores[:, :, 1:].mean((2, 3))
    fresh = independent.mean(2)
    details = []
    for i, g in enumerate(groups):
        rules = calls[g]
        for name, series in [
            ("archived_min", data["loss"][i]),
            ("original_875", reference[i, :, 0]),
            ("matched_min", old[i].mean(1)),
            ("matched_875", old[i, :, 0]),
            ("new_875", independent[i, :, 0]),
        ]:
            rules[name] = int(STEPS[series.argmin()])
        for j, t in enumerate(STEPS):
            details.append(
                dict(
                    group=g,
                    step=t,
                    original=data["loss"][i, j],
                    local=old[i, j].mean(),
                    high=reference[i, j, 0],
                    new_high=independent[i, j, 0],
                    fresh=fresh[i, j],
                    **{f"seed_{s}": scores[i, j, n].mean() for n, s in enumerate(SEEDS)},
                )
            )
    rows, summary = assess(groups, fresh, STEPS, calls)
    write_csv(output / "new-noise-scores.csv", rows)
    write_csv(output / "new-noise-summary.csv", summary)
    write_csv(output / "new-noise.csv", details)
    write_csv(output / "seed-folds.csv", noise_folds(scores, groups))
    write_csv(output / "budgets.csv", budgets(scores, groups))
    products = np.array([g.split("/")[0] for g in groups])
    checks = []
    for name, idx in [("mid_v_625", 1), ("mid_k_875", None), ("clean_rank", None), ("norm", None)]:
        ix = data["names"].tolist().index(name)
        x = data["features"][:, 1:, ix : ix + 1]
        for source, mat in [("legacy", reference), ("new", independent)]:
            target = (
                mat[:, :, idx] if idx is not None else (data["loss"] if source == "legacy" else fresh)
            )
            cor, sgn, p, per = test_panel(x, target, products)
            for k, op in enumerate(TESTS):
                checks.append(
                    dict(
                        name=name,
                        target="625" if idx is not None else "all",
                        source=source,
                        op=op,
                        r=cor[k, 0],
                        signs=sgn[k, 0],
                        **dict(zip(np.unique(products), per[:, k, 0])),
                    )
                )
    write_csv(output / "recheck.csv", checks)
    atomic_json(
        output / "replay.json",
        dict(
            sha=receipt,
            seeds=SEEDS,
            count=int(scores.size),
            mean_relative_error=float(abs(old.mean(2) / data["loss"] - 1).mean()),
            max_relative_error=float(abs(old.mean(2) / data["loss"] - 1).max()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "decisions", "repeated", "output"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
