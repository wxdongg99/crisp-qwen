"""Causal template-transfer readouts, independent of evaluation curves and validation data."""

import numpy as np
from crisp_qwen.core.io import require
from research.t2i.t2i_gain_bank import END, TIMES, NOISE, BATCH
from research.t2i.t2i_isolate_train import rotation
from research.t2i.t2i_window_select import precompute, rolling, alarm

PRIMARY = "isolated_rank"
START = 200
GAP = 10
LIMIT = 0.10
SPEED = 0.05
COUNT = 80
EPS = 1e-12


def snr(x):
    z = np.asarray(x, float)
    if len(z) < 2 or z.std(ddof=1) <= EPS:
        return None
    return float(z.mean() / z.std(ddof=1))


def rank_motion(rank, left, right):
    """A bounded, continuous change of the mean rank, standardized to 100 updates."""
    start = max(GAP, left)
    rate = 100 * abs(rank[right] - rank[start]) / (right - start)
    return rate / (rate + SPEED)


def low_signal(strength, motion=0.0, batch=1.0):
    return bool(strength is not None and batch > 0 and strength <= LIMIT * (1 - motion))


def first_pair(flags, dates, repeat=True):
    """Rollback one observation only after seeing its confirmation. Missing events break a pair."""
    last = None
    for s in dates:
        if flags.get(s, False):
            if not repeat:
                return s, s, True
            if last is not None:
                return last, s, True
            last = s
        else:
            last = None
    return END, END, False


def count_prior(n, scale=COUNT):
    return max(START, min(END, n * scale))


def anchor(signals, dates, n):
    """Confirm only near the count budget. A miss preserves the count checkpoint, charging for lookahead."""
    center = count_prior(n)
    checked = [s for s in dates if 0.75 * center <= s <= 1.25 * center]
    s, cost, hit = first_pair(signals, checked)
    if hit:
        return s, cost, True
    return center, max([center, *checked]), False


def exposure(orders, n):
    counts = np.cumsum(np.stack([np.bincount(x, minlength=n) for x in orders]), axis=0)
    require(
        counts.shape == (END, n) and np.all(counts.sum(1) == np.arange(1, END + 1) * BATCH),
        "Bad exposure",
    )
    return counts


def count_choices(visits):
    n = visits.shape[1]
    steps = np.arange(START, END + 1, GAP)
    subset = visits[steps - 1]
    effective = subset.sum(1) ** 2 / np.sum(subset**2, axis=1)
    out = {}
    for name, value in (
        ("count80", count_prior(n)),
        ("count100", count_prior(n, 100)),
        ("active80", count_prior(n - 1)),
        ("fixed500", 500),
        ("fixed250", 250),
    ):
        out[name] = value, value, False
    for name, mask in (
        ("median320", np.median(subset, axis=1) >= COUNT * BATCH),
        ("effective80", steps >= COUNT * effective),
    ):
        chosen = int(steps[mask][0]) if mask.any() else END
        out[name] = chosen, chosen, bool(mask.any())
    return out


def observations(events, held, n):
    """All gains use measurements immediately around the same actual optimizer update."""
    left = np.asarray([e["before"] for e in events])
    right = np.asarray([e["after"] for e in events])
    require(
        left.shape == right.shape == (len(held), len(NOISE), n, len(TIMES))
        and np.array_equal(right[:-1], left[1:])
        and np.isfinite(left).all()
        and np.isfinite(right).all()
        and min(left.min(), right.min()) > 0,
        "Unmatched template probes",
    )
    used = np.zeros((len(events), n), bool)
    for k, e in enumerate(events):
        used[k, e["used"]] = True
    idx = np.arange(len(events))
    x = left[idx, :, held, :]
    y = right[idx, :, held, :]
    log = np.log(left) - np.log(right)
    per = log.mean((1, 3))
    all_batch = (per * used).sum(1) / used.sum(1)
    outside = ~used
    outside[idx, held] = False
    count = outside.sum(1)
    other = np.divide((per * outside).sum(1), count, out=np.full(len(events), np.nan), where=count > 0)
    return dict(
        fraction=1 - y / x,
        log=np.log(x) - np.log(y),
        absolute=x - y,
        seen=used[idx, held],
        batch=all_batch,
        other=other,
        train=np.log([e["batch_before"] / e["batch_after"] for e in events]),
    )


def summarize(obs, rank, left, end):
    """Summarize paired increments only. Specifically mark windows straddling a rotation."""
    q = slice(left, end)
    z = obs["fraction"][q]
    log_gain = obs["log"][q]
    log_steps = log_gain.mean((1, 2))
    values = z.mean((1, 2))
    batch = obs["batch"][q]
    other = obs["other"][q]
    motion = rank_motion(rank, left, end)
    return dict(
        step=end,
        left=left,
        rank=rank[end],
        motion=motion,
        threshold=LIMIT * (1 - motion),
        gain=values.sum(),
        snr=snr(values),
        sd=values.std(ddof=1),
        cumulative=log_steps.sum(),
        snr_log=snr(log_steps),
        snr_absolute=snr(obs["absolute"][q].mean((1, 2))),
        batch=batch.sum(),
        snr_batch=snr(batch),
        actual=obs["train"][q].sum(),
        other=np.nansum(other) if np.isfinite(other).any() else None,
        other_steps=int(np.isfinite(other).sum()),
        hits=int(obs["seen"][q].sum()),
        draws_positive=int((z.mean((0, 2)) > 0).sum()),
        **{f"t{t}": float(v) for t, v in zip(TIMES, log_gain.mean(1).sum(0))},
    )


def quarter_snr(log_gain):
    """Four consecutive quarter-block increments, one draw and four noise levels, no extra batch probe."""
    n = len(log_gain)
    require(n % 4 == 0, "Partial block")
    y = log_gain[:, 0].mean(1).reshape(4, -1).sum(1)
    strength = snr(y)
    return None if strength is None else strength / np.sqrt(n / 4)


def readouts(job, seed, events, orders, span, rank, isolated):
    h = rotation(job, seed, span)
    n = len(job["ids"])
    visits = exposure(orders, n)
    obs = observations(events, h, n)
    require(not isolated or not obs["seen"].any(), "Isolation breached")
    windows = []
    blocks = []
    for end in range(span, END + 1, GAP):
        start = end - span
        q = summarize(obs, rank, start, end)
        q.update(source=job["ids"][h[end - 1]], mixed=int(end % span != 0))
        windows.append(q)
        if end % span:
            continue
        held = h[start]
        history = [i for i in range(start) if held in orders[i]]
        e = visits[end - 1]
        part = obs["log"][start:end]
        endpoints = np.log(np.array(events[start]["before"])[:, held]) - np.log(
            np.array(events[end - 1]["after"])[:, held]
        )
        require(np.allclose(part.sum(0), endpoints, atol=1e-10, rtol=0), "Different source at boundary")
        blocks.append(
            dict(
                q,
                prior_visits=sum(row.count(held) for row in orders[:start]),
                gap_before=start - history[-1] if history else None,
                novel=int(not history),
                visits_min=int(e.min()),
                visits_max=int(e.max()),
                effective=e.sum() ** 2 / float(e @ e),
                sparse_snr=quarter_snr(part),
                sparse_gain=part[:, 0].mean(1).sum(),
                first_half=part[: span // 2].mean((1, 2)).sum(),
                second_half=part[span // 2 :].mean((1, 2)).sum(),
            )
        )
    return visits, windows, blocks


def baselines(events, n, rank):
    """Recompute the pre-existing all-out-of-batch Q2 on each arm's own weights."""
    changes = precompute(events, n)
    rows = [dict(step=s, width=100, **rolling(changes, s, 100)) for s in range(START, END + 1, GAP)]
    q2 = alarm(rows, "Q2")[:3]
    from research.t2i.t2i_window_select import plateau

    gate = next((s for s in sorted(rank) if plateau(rank, s)), None)
    return dict(Q2=q2, old_rank_Q2=alarm(rows, "Q2", gate)[:3]), rows


def choose(blocks, windows, visits, all_q2):
    n = visits.shape[1]
    dates = [r["step"] for r in blocks if r["step"] >= START]
    scored = {r["step"]: r for r in blocks}
    base = {r["step"]: r for r in all_q2}
    tests = {
        "isolated_gain": lambda q: q["cumulative"] <= 0 and q["batch"] > 0,
        "isolated_snr": lambda q: low_signal(q["snr"], 0, q["batch"]),
        PRIMARY: lambda q: low_signal(q["snr"], q["motion"], q["batch"]),
        "no_batch": lambda q: low_signal(q["snr"], q["motion"]),
        "batch_gap": lambda q: q["batch"] > 0 and q["cumulative"] <= 0.10 * q["batch"],
        "absolute": lambda q: low_signal(q["snr_absolute"], q["motion"], q["batch"]),
        "log_snr": lambda q: low_signal(q["snr_log"], q["motion"], q["batch"]),
        "cheap": lambda q: low_signal(q["sparse_snr"], q["motion"]),
        "cheap_sign": lambda q: q["sparse_gain"] <= 0,
        "Q2_block": lambda q: low_signal(base[q["step"]]["snr"]),
    }
    flags = {k: {s: test(scored[s]) for s in dates} for k, test in tests.items()}
    picks = {k: first_pair(f, dates) for k, f in flags.items()}
    picks["first_warning"] = first_pair(flags[PRIMARY], dates, False)
    picks["anchored"] = anchor(flags[PRIMARY], dates, n)
    picks["fixed500_block"] = (min(dates, key=lambda t: (abs(t - 500), t)),) * 2 + (False,)
    picks["count80_block"] = (min(dates, key=lambda t: (abs(t - count_prior(n)), t)),) * 2 + (False,)
    for k in ("isolated_snr", PRIMARY):
        valid = {q["step"]: tests[k](q) for q in windows if q["step"] >= START}
        picks["rolling_" + k] = first_pair(valid, sorted(valid))
    picks.update(count_choices(visits))
    return picks
