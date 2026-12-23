"""Post-seal controls: label stability, exposure, matched isolation, EMA, and selection cost."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from crisp_qwen.core.io import read, require, staged_dir, atomic_json, write_csv
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_gain_analysis import data, association
from research.t2i.t2i_gain_review import verify as previous_seal
from research.t2i.t2i_gain_bank import SEEDS, DENSE
from research.t2i.t2i_isolate_train import SPANS, rotation
from research.t2i.t2i_isolate_rules import observations, END, PRIMARY
from research.t2i.t2i_isolate_score import by_group, curves, reduce_scores
from research.t2i.t2i_isolate_seal import verify, jobs, trace
from research.t2i.t2i_stopping_audit import nearest, excess
from research.t2i.t2i_window_select import NEW_SEEDS


def checked(root):
    r = root / "report"
    obj = read(r / "score.json")
    require(
        verify(root) == obj["seal"]
        and all(digest(r / key) == value for key, value in obj["files"].items()),
        "Invalid scores",
    )
    return digest(r / "score.json")


def historical(gain, old):
    for folder, step, seeds in ((gain, 100, SEEDS), (old, 10, NEW_SEEDS)):
        jobs0 = read(folder / "bank/plan.json")
        meta = read(folder / "report/score.json")
        require(
            meta["seal"]
            == (previous_seal(folder) if step == 100 else digest(folder / "locked/lock.json"))
            and meta["files"]["loss.csv"] == digest(folder / "report/loss.csv"),
            "Historical report drift",
        )
        values = curves(data(folder / "report/loss.csv"))
        fixed = list(range(200, 1001, step))
        for j in jobs0:
            g = j["group"]
            if step == 10 and g not in DENSE:
                continue
            n = len(j["ids"])
            for seed in seeds:
                loss = values[seed, g, "raw"]
                floor = min(loss[s] for s in fixed)
                for key, t in (("80n", 80 * n), ("100n", 100 * n), ("fixed500", 500)):
                    s = nearest(fixed, t)
                    yield dict(
                        grid=step,
                        seed=seed,
                        group=g,
                        n=n,
                        method=key,
                        nominal=t,
                        step=s,
                        clipped=int(t > fixed[-1] or t < fixed[0]),
                        best=min(fixed, key=loss.get),
                        excess=excess(loss[s], floor),
                        mse=loss[s],
                        minimum=floor,
                    )


def after_return(events, orders, source, stop, steps=20):
    """Diagnostic only: a previously withheld source is eligible again in the next block."""
    if stop + steps > len(events):
        return dict(after20=None, first_visit=None, direct20=None, visits20=None)
    active = np.array([source in row for row in orders[stop : stop + steps]])
    log = np.log(np.array(events[stop]["before"])[:, source])
    diffs = []
    for e in events[stop : stop + steps]:
        ending = np.log(np.array(e["after"])[:, source])
        diffs.append((log - ending).mean())
        log = ending
    return dict(
        after20=sum(diffs),
        first_visit=int(np.flatnonzero(active)[0]) + 1 if active.any() else None,
        direct20=np.sum(np.array(diffs)[active]),
        visits20=int(active.sum()),
    )


def matched_blocks(path, old):
    """Partition log changes in the original paired schedule into seen and unseen at that update."""
    blocks = data(path / "locked/blocks.csv")
    span = int(blocks[0]["span"])
    loss = curves(data(path / "report/loss.csv"))
    for tag, seed, j in jobs(path):
        g, n = j["group"], len(j["ids"])

        def use(which):
            return [
                r
                for r in blocks
                if r["seed"] == seed and r["group"] == g and (r["arm"] == "original") == which
            ]

        primary = use(False)
        reference = use(True)
        held = rotation(j, seed, span)
        base = read(old / f"observations/{tag}/signals.json")["signals"]
        before = observations(base, held, n)
        original_orders = [x["src"] for x in trace(old, tag)["updates"]]
        increments = before["log"].mean((1, 2))
        orders = [x["src"] for x in trace(path, tag)["updates"]]
        v = loss[seed, g, "raw"]
        events = read(path / f"observations/{tag}/signals.json")["signals"]
        require(len(primary) == len(reference) == END // span, "Missing isolated block")
        for a, b in zip(primary, reference):
            left, right = int(a["left"]), int(a["step"])
            in_train = before["seen"][left:right]
            h = increments[left:right]
            require(
                a["source"] == b["source"] == j["ids"][held[left]]
                and a["hits"] == 0
                and np.isclose(h.sum(), b["cumulative"])
                and b["hits"] == in_train.sum(),
                "Broken pair",
            )
            visits = np.bincount([k for batch in orders[left:right] for k in batch], minlength=n)
            require(visits[held[left]] == 0 and visits.sum() == 4 * span, "Wrong count")
            yield dict(
                a,
                **after_return(events, orders, held[left], right),
                original20=after_return(base, original_orders, held[left], right)["after20"],
                paired_total=h.sum(),
                paired_seen=h[in_train].sum(),
                paired_omitted=h[~in_train].sum(),
                paired_omitted_n=int((~in_train).sum()),
                paired_hits=int(in_train.sum()),
                current_val=v.get(right),
                next_drop=np.log(v[right] / v[right + span])
                if right in v and right + span in v
                else None,
                exposure=" ".join(map(str, visits)),
                warning=int(a["snr"] != "" and a["snr"] <= a["threshold"] and a["batch"] > 0),
            )


def relationships(pairs):
    for (span, seed), sessions in by_group(pairs, ["span", "seed"]).items():
        for field in (
            "cumulative",
            "snr",
            "batch",
            "motion",
            "rank",
            "actual",
            "threshold",
            "sparse_snr",
        ):
            groups = by_group([v for v in sessions if v["next_drop"] is not None], ["group"])
            if not all(q[field] != "" for v in groups.values() for q in v):
                continue
            x, y = [
                np.array([[q[k] for q in sorted(g, key=lambda a: a["step"])] for g in groups.values()])
                for k in (field, "next_drop")
            ]
            require(x.shape == y.shape == (4, (END - 200) // int(span)), "Wrong forecast horizon")
            a, b = rankdata(x, axis=1), rankdata(y, axis=1)
            raw = [np.corrcoef(u, v)[0, 1] for u, v in zip(a, b) if min(np.ptp(u), np.ptp(v)) > 0]
            yield dict(
                span=span,
                seed=seed,
                metric=field,
                pairs=x.size,
                raw=np.mean(raw) if raw else None,
                within_step=association(x, y),
                positive=sum(c > 0 for c in raw),
                tracks=len(raw),
            )


def ema_factors(rows):
    keys = ("seed", "group", "scope")
    for (seed, g, scope), sub in by_group(rows, keys).items():
        items = {(q["variant"], q["method"]): q for q in sub}
        raw80, raw100, ema80, ema100 = (
            items[c, m] for c, m in (("raw", "80n"), ("raw", "100n"), ("ema", "80n"), ("ema", "100n"))
        )
        gain = ema100["ref_pct"] - raw80["ref_pct"]
        late = raw100["ref_pct"] - raw80["ref_pct"]
        smooth = ema100["ref_pct"] - raw100["ref_pct"]
        require(
            np.isclose(gain, late + smooth)
            and np.isclose(
                1 + ema100["ref_pct"] / 100,
                (1 + ema100["floor_change_pct"] / 100) * (1 + ema100["excess"] / 100),
            ),
            "Invalid denominator",
        )
        yield dict(
            scope=scope,
            seed=seed,
            group=g,
            raw80_step=raw80["step"],
            ema100_step=ema100["step"],
            raw80=raw80["ref_pct"],
            raw100=raw100["ref_pct"],
            ema80=ema80["ref_pct"],
            ema100=ema100["ref_pct"],
            ema100_own=ema100["excess"],
            ema100_joint=ema100["joint_pct"],
            raw80_joint=raw80["joint_pct"],
            raw80_own=raw80["excess"],
            raw_best=ema100["raw_best"],
            ema_best=ema100["best"],
            floor_change_pct=ema100["floor_change_pct"],
            later_raw_pp=late,
            smoothing_at_100n_pp=smooth,
            smoothing_at_80n_pp=ema80["ref_pct"] - raw80["ref_pct"],
            later_ema_pp=ema100["ref_pct"] - ema80["ref_pct"],
            joint_change_pp=gain,
        )


def flatness(rows):
    """Use matched fine grids for raw and EMA. Near-optimal regions may be disconnected."""
    for (seed, g), both in by_group(rows, ("seed", "group")).items():
        common = min(v["mse"] for v in both)
        for kind in ("raw", "ema"):
            items = sorted((v for v in both if v["variant"] == kind), key=lambda v: v["step"])
            q = np.array([v["mse"] for v in items])
            t = np.array([v["step"] for v in items])
            require(len(q) >= 91 and np.all(np.diff(t) == 10), "Sparse smoothing curve")
            active = q <= q.min() * 1.05
            edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
            lo, hi = max(edges, key=lambda r: r[1] - r[0])
            yield dict(
                seed=seed,
                group=g,
                variant=kind,
                points=len(q),
                own_points=int(active.sum()),
                own_pct=100 * active.mean(),
                joint_pct=100 * np.mean(q <= common * 1.05),
                longest_start=t[lo],
                longest_end=t[hi - 1],
                longest_points=hi - lo,
                segments=len(edges),
                variation=np.median(abs(np.diff(np.log(q)))),
            )


def costs(root):
    for span in SPANS:
        for j in read(root / "bank/plan.json"):
            if not j["dense"]:
                continue
            i = j["index"]
            q = read(root / f"checks/bench-{span}-{i}.json")
            require(
                q["exact"]
                and q["group"] == j["group"]
                and q["span"] == span
                and all(len(z["times"]) == q["updates"] for z in q["rows"]),
                "Bad paired cost",
            )
            control, live, again = q["rows"]
            yield dict(
                site="local" if i in (2, 12) else "company",
                device=q["device"],
                group=q["group"],
                updates=q["updates"],
                span=span,
                reads=live["probes"],
                base_s=q["base_seconds"],
                measured_pct=q["measured_pct"],
                hook_pct=q["paired_hook_pct"],
                mib=live["mib"],
                drift_pct=excess(sum(again["times"]), sum(control["times"])),
                exact=int(q["exact"]),
            )


def transfer(old, rows):
    """Hindsight diagnostic only. Transfer frozen stop times, never refit them on old outcomes."""
    v = curves(data(old / "report/loss.csv"))
    by = {(q["span"], q["seed"], q["group"], q["method"]): q for q in rows if q["arm"] == "original"}
    for q in rows:
        if q["arm"] == "original" or q["method"] not in (
            PRIMARY,
            "isolated_snr",
            "isolated_gain",
            "anchored",
            "rolling_isolated_rank",
            "Q2",
            "LAR",
            "cheap",
            "fixed500",
            "count80",
        ):
            continue
        w, s, g = q["span"], q["seed"], q["group"]
        x = v[s, g, "raw"]
        err = excess(x[q["step"]], min(x.values()))
        yield dict(
            span=w,
            seed=s,
            group=g,
            method=q["method"],
            step=q["step"],
            isolated_excess=q["excess"],
            transferred_excess=err,
            **{f"vs_{k}": err - by[w, s, g, k]["excess"] for k in ("fixed500", "count80", "Q2", "LAR")},
        )


def evaluate(root, old, gain):
    hashes = {arm: checked(root / arm) for arm in ("100", "200", "ema")}
    pairs = [q for arm in ("100", "200") for q in matched_blocks(root / arm, old)]
    tables = dict(
        blocks=pairs,
        forecast=list(relationships(pairs)),
        ema_factors=list(ema_factors(data(root / "ema/report/selected.csv"))),
        costs=list(costs(root)),
        flatness=list(flatness(data(root / "ema/report/loss.csv"))),
        history=list(historical(gain, old)),
    )
    for stem in ("summary", "selected", "paired"):
        tables["iso_" + stem] = [
            r for arm in ("100", "200") for r in data(root / arm / f"report/{stem}.csv")
        ]
    for stem in ("summary", "selected"):
        tables["ema_" + stem] = data(root / f"ema/report/{stem}.csv")
    tables["history_summary"] = [
        dict(grid=key[0], method=key[1], seed=key[2], **reduce_scores([v["excess"] for v in xs]))
        for key, xs in by_group(tables["history"], ("grid", "method", "seed")).items()
    ]
    tables["transferred"] = list(transfer(old, tables["iso_selected"]))
    sensitivity = []
    for (arm, span, method), vals in by_group(tables["iso_selected"], ("arm", "span", "method")).items():
        if method not in (PRIMARY, "isolated_snr", "count80", "fixed500", "Q2", "anchored", "LAR"):
            continue
        for product in DENSE:
            subset = [v for v in vals if v["group"] != product]
            sensitivity.append(
                dict(
                    arm=arm,
                    span=span,
                    method=method,
                    excluded=product,
                    **reduce_scores([v["excess"] for v in subset]),
                )
            )
    tables["remove_one"] = sensitivity
    with staged_dir(root / "analysis") as dest:
        for k, v in tables.items():
            write_csv(dest / (k + ".csv"), v)
        atomic_json(
            dest / "audit.json",
            dict(scores=hashes, files={f.name: digest(f) for f in sorted(dest.iterdir())}),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "gain"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
