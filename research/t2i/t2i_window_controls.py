"""Secondary training-only controls. Bind them separately without changing the primary choices."""

from pathlib import Path
import argparse
from collections import defaultdict
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, staged_dir, write_csv, atomic_json
from research.t2i.t2i_loss_panel import csv_rows
from research.t2i.t2i_gain_bank import windows, END
from research.t2i.t2i_gain_select import candidates
from research.t2i.t2i_window_train import dense_records
from research.t2i.t2i_window_select import alarm, precompute


def verify(root):
    path = root / "locked/lock.json"
    lock = read(path)
    require(
        lock["design"] == digest(root / "design.txt")
        and lock["weights"] == digest(root / "weights.json")
        and lock["code"] == digest(Path(__file__).with_name("t2i_window_select.py"))
        and set(lock["files"]) == {"decisions.csv", "rank.csv", "signals.csv", "receipts.json"}
        and all(digest(root / "locked" / f) == h for f, h in lock["files"].items()),
        "Invalid selection seal",
    )
    return digest(path), lock["online"]


def previous_events(events, n, stride):
    table = [e["used"] for e in events]
    slots = windows(table, list(range(n)), n, stride)
    return [dict(events[s - 1], end=end) for s, end in slots.items()]


def single(events, n):
    """Sample one independent draw, one time and one excluded template on scheduled steps."""
    steps, values = [], []
    for e in events:
        rest = sorted(set(range(n)) - set(e["used"]))
        s = e["step"]
        if s % 10 or not rest:
            continue
        j = s // 10 - 1
        index = (j % 4, rest[j % len(rest)], (j // 4) % 4)
        left, right = [np.asarray(e[key])[index] for key in ("before", "after")]
        steps.append(s)
        values.append((left - right) / left)
    return np.asarray(steps), np.asarray(values)


def redraws(events, n):
    old = previous_events(events, n, 10)
    steps, x = single(events, n)
    tracks = {
        "every10": precompute(old, n)[:2],
        "every50": precompute(previous_events(events, n, 50), n)[:2],
        "one10": (steps, x[:, None, None]),
    }
    return old, {k: (s, v.mean((1, 2))) for k, (s, v) in tracks.items()}


def reduced(series, grid, width):
    steps, values = series
    for s in range(200, END + 1, grid):
        z = values[(steps > s - width) & (steps <= s)]
        if not len(z):
            continue
        sd = z.std(ddof=1) if len(z) > 1 else 0
        yield dict(
            step=s, width=width, gain=z.mean(), n=len(z), snr=z.mean() / sd if sd > 1e-12 else None
        )


def control_choices(rows, gate, grid, thin):
    """Compare equal windows, trigger cadence, and retaining pre-gate history."""
    w = rows[0]["width"]
    if any(x["snr"] is not None for x in rows):
        start = None if gate is None else max(0, gate - w)
        yield "carry_Q2", alarm(rows, "Q2", start, confirm_gap=grid), gate
        if grid == 10:
            yield "disjoint_Q2", alarm(rows, "Q2", confirm_gap=w), 0
            yield "disjoint_rank_Q2", alarm(rows, "Q2", gate, confirm_gap=w), gate
    for label, series in thin.items():
        sub = list(reduced(series, grid, w))
        if label == "every50" and w == 50:
            continue
        for prefix, start in (("", 0), ("rank_", gate)):
            yield prefix + label + "_Q2", alarm(sub, "Q2", start, confirm_gap=grid), start


def seal(root, plan):
    key, online = verify(root)
    weights = read(root / "weights.json")
    current = {(int(x["seed"]), x["group"]): x for x in csv_rows(root / "lar.csv")}
    signals = defaultdict(list)
    for q in csv_rows(root / "locked/signals.csv"):
        signals[int(q["seed"]), q["group"], int(q["grid"]), int(q["width"])].append(
            dict(step=int(q["step"]), width=int(q["width"]), snr=float(q["snr"]) if q["snr"] else None)
        )
    extra, prev = [], []
    cache = {}
    jobs = read(plan)
    for d in csv_rows(root / "locked/decisions.csv"):
        if d["method"] != "rank_only":
            continue
        seed, g, w, gap = int(d["seed"]), d["group"], int(d["width"]), int(d["grid"])
        i = int(d["index"])
        job = jobs[i]
        tag = f"{seed}-{i}"
        gate = int(d["gate"]) if d["gate"] else None
        lar = current[seed, g]
        require(job["group"] == g and weights[tag][lar["selected"]] == lar["sha"], "Unpaired LAR")
        extra.append(
            dict(
                d,
                method="LAR_current",
                selected=lar["selected"],
                cost=lar["selected"],
                trigger=lar["trigger"],
                gate="",
                first="",
                eligible="",
                sha=lar["sha"],
            )
        )
        if online:
            if tag not in cache:
                events, track, _ = dense_records(root, job, seed)
                require(track == weights[tag], "Mismatched monitor")
                old, cache[tag] = redraws(events, len(job["ids"]))
                for cadence, panel, window in ((100, "main", 100), (10, "dense30", 30)):
                    _, _, choices = candidates(old, len(job["ids"]), cadence, window, {})
                    s, end, trigger = choices["joint"]
                    prev.append(
                        dict(
                            seed=seed,
                            group=g,
                            panel=panel,
                            method="joint",
                            selected=s,
                            cost=end,
                            alarm=int(trigger),
                            weight=track[str(s)],
                        )
                    )
        if not online and gap == 100 and w == 50:
            continue
        rows = signals[seed, g, gap, w]
        for name, (s, cost, hit, valid, first), delay in control_choices(
            rows, gate, gap, cache.get(tag, {})
        ):
            extra.append(
                dict(
                    d,
                    method=name,
                    selected=s,
                    cost=cost,
                    trigger=int(hit),
                    gate=delay,
                    first=first,
                    eligible=valid,
                    sha=weights[tag][str(s)],
                )
            )
    require(len(weights) == len(current) and (not online or len(prev) == 16), "Missing controls")
    with staged_dir(root / "controls") as dest:
        write_csv(dest / "decisions.csv", extra)
        if prev:
            write_csv(dest / "previous.csv", prev)
        atomic_json(
            dest / "seal.json",
            dict(
                primary=key,
                model=digest(root / "lar.csv"),
                protocol=digest(root / "secondary.txt"),
                plan=digest(plan),
                code=digest(Path(__file__)),
                files={f.name: digest(f) for f in sorted(dest.iterdir())},
            ),
        )


def control_key(root):
    key, online = verify(root)
    seal = root / "controls/seal.json"
    d = read(seal)
    names = {"decisions.csv", "previous.csv"} if online else {"decisions.csv"}
    require(
        d["primary"] == key
        and d["code"] == digest(Path(__file__))
        and d["model"] == digest(root / "lar.csv")
        and d["protocol"] == digest(root / "secondary.txt")
        and (not online or d["plan"] == digest(root / "bank/plan.json"))
        and set(d["files"]) == names
        and all(digest(root / "controls" / k) == v for k, v in d["files"].items()),
        "Unverified controls",
    )
    return digest(seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plan", type=Path)
    seal(**vars(p.parse_args()))
