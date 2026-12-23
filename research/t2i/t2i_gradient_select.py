"""Pure training-probe summaries and causal policies. No reference metrics or fitted thresholds."""

from pathlib import Path
import argparse
import numpy as np
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, require, write_csv, atomic_json, staged_dir

LEVELS = (875, 625, 375, 125)
BLOCKS = {"early": slice(0, 10), "mid": slice(10, 22), "late": slice(22, 32)}
PRIMARY = "P2_transfer"
FIELDS = ("cos", "dot", "normalized", "conflict", "rank")


def metrics(gram):
    """Return batched geometry across distinct sources. Rank uses singular-value entropy."""
    a = np.asarray(gram, dtype=float)
    n = a.shape[-1]
    require(n >= 2 and a.shape[-2] == n and np.isfinite(a).all(), "Invalid Gram matrix")
    off = ~np.eye(n, dtype=bool)
    norm = np.diagonal(a, axis1=-2, axis2=-1)
    require((norm > 0).all(), "Degenerate source gradient")
    dots = a[..., off]
    cosine = a / np.sqrt(norm[..., None] * norm[..., None, :])
    eigen = np.linalg.eigvalsh(a)
    require((eigen[..., 0] >= -1e-5 * eigen[..., -1]).all(), "Not positive semidefinite")
    sing = np.sqrt(eigen.clip(0))
    p = sing / sing.sum(-1, keepdims=True)
    rank = np.exp(-(p * np.log(p.clip(1e-30))).sum(-1)) / n
    return dict(
        cos=cosine[..., off].mean(-1),
        dot=dots.mean(-1),
        normalized=dots.mean(-1) / norm.mean(-1),
        conflict=(dots < 0).mean(-1),
        rank=rank,
    )


def transfer(gram, trial):
    """A donor i always updates for the recipient (i+1) mod n, within the same t."""
    n = gram.shape[-1]
    require(trial.shape == gram.shape[:-1] + (4,), "Unpaired updates")
    before, other, own, lr = np.moveaxis(trial, -1, 0)
    baseline = np.roll(before, -1, axis=-1)
    gain = baseline - other
    predicted = lr * gram[..., np.arange(n), (np.arange(n) + 1) % n]
    require((before > 0).all() and (lr > 0).all(), "Invalid losses or steps")
    return dict(
        loss=before.mean(-1),
        gain=gain.mean(-1) / before.mean(-1),
        proxy=predicted.mean(-1) / before.mean(-1),
        self_gain=(before - own).mean(-1) / before.mean(-1),
        positive=(gain > 0).mean(-1),
        agreement=(np.sign(predicted) == np.sign(gain)).mean(-1),
    )


def extract(root, job, step, code):
    i = job["index"]
    path = root / "raw" / str(i) / str(step)
    packet = read(path / "done.json")
    expected = dict(
        job=i,
        step=step,
        weight=job["weights"][str(step)],
        bank=job["sha"],
        code=code,
        times=list(LEVELS),
        delta=0.05,
    )
    require(
        packet["spec"] == expected and packet["sha"] == digest(path / "data.npz"), "Wrong probe or weight"
    )
    base = dict(panel="dense" if job["dense"] else "original", group=job["group"], step=step)
    n = len(job["ids"])
    with np.load(path / "data.npz", allow_pickle=False) as z:
        a = z["gram"].astype(float)
        require(a.shape == (4, 32, 4, n, n), "Incomplete layers")
        total = a.sum((1, 2))
        trial = z["trial"].astype(float)
        m = {**metrics(total), **transfer(total, trial)}
        half = step in (200, 500, 800)
        require(half == ("half" in z.files), "Wrong finite-step controls")
        if half:
            small = z["half"].astype(float)
            require(
                np.array_equal(trial[..., 0], small[..., 0])
                and np.array_equal(trial[..., 3], small[..., 3] * 2),
                "Unpaired half step",
            )
            for k, v in transfer(total, small).items():
                m["half_" + k] = v
    m["cheap"] = metrics(total[:, :3, :3])["cos"]
    bands = {k: a[:, sl].sum((1, 2)) for k, sl in BLOCKS.items()}
    bands.update({k: a[:, :, j].sum(1) for j, k in enumerate("qkvo")})
    for k, v in bands.items():
        for name, values in metrics(v).items():
            m[k + "_" + name] = values
    layers = metrics(a.sum(2))
    records = []
    for j, t in enumerate(LEVELS):
        row = dict(**base, t=t, n=n, seconds=packet["seconds"], device=packet["device"])
        for k in ("loss", "gain", "proxy", "self_gain", "positive", "agreement"):
            row["half_" + k] = None
        row.update({k: v[j] for k, v in m.items()})
        records.append(row)
    return records, layers, digest(path / "done.json")


def decide(steps, values, window=1, confirm=2, limit=1000):
    """First nonpositive trailing mean, rolling back only after confirmation."""
    streak = 0
    for j, (s, v) in enumerate(zip(steps, values)):
        if s > limit:
            break
        if s < 200 or j + 1 < window:
            continue
        streak = streak + 1 if np.mean(values[j + 1 - window : j + 1]) <= 0 else 0
        if streak >= confirm:
            return int(steps[j - confirm + 1]), int(s), True
    return limit, limit, False


def policies(steps, rows, dense):
    def col(name):
        return np.array([x[name] for x in rows], float).reshape(len(steps), 4)

    def avg(name):
        return col(name).mean(1)

    signals = {
        "P1_cos": avg("cos"),
        PRIMARY: avg("gain"),
        "P2_dot": avg("normalized"),
        "P3_conflict": 0.5 - avg("conflict"),
        "P3_rank": -np.diff(avg("rank"), prepend=np.nan),
    }
    for key in ("cos", "gain"):
        for j, t in enumerate(LEVELS):
            signals[f"P4_{key}_{t}"] = col(key)[:, j]
        signals["P4_" + key + "_high"] = col(key)[:, :2].mean(1)
        signals["P4_" + key + "_low"] = col(key)[:, 2:].mean(1)
    for k in BLOCKS:
        signals["P5_" + k] = avg(k + "_cos")
    for key, values in signals.items():
        yield key, decide(steps, values, 3 if dense else 1)
        if dense:
            yield key + "_50", decide(steps, values, 5)
    sparse = np.isin(steps, [200, 400, 600, 800])
    for key in ("gain", "cos", "normalized", "cheap"):
        values = col(key)[:, :2].mean(1) if key == "cheap" else avg(key)
        yield "sparse_" + key, decide(steps[sparse], values[sparse], confirm=1, limit=800)


def freeze(root):
    tasks = read(root / "bank/tasks.json")
    code = digest(root / "research/t2i/t2i_gradient_probe.py")
    require(len(tasks) == 32 and len({(j["dense"], j["group"]) for j in tasks}) == 32, "Wrong panel")
    results, decisions, blocks, keys = [], [], [], []
    verified = {}
    for task in tasks:
        require(digest(root / "bank" / task["bank"]) == task["sha"], "Wrong training cache")
        steps = np.arange(10, 1001, 10) if task["dense"] else np.arange(100, 1001, 100)
        group = task["group"]
        rows = []
        for s in steps:
            data, b, h = extract(root, task, int(s), code)
            rows.extend(data)
            blocks.append(np.stack([b[k] for k in FIELDS]))
            key = f"{task['index']}/{s}"
            keys.append(key)
            verified[key] = h
        results.extend(rows)
        for name, (selected, cost, trigger) in policies(steps, rows, task["dense"]):
            decisions.append(
                dict(
                    panel=rows[0]["panel"],
                    group=group,
                    method=name,
                    selected=selected,
                    cost=cost,
                    trigger=int(trigger),
                )
            )
    require(len(verified) == 680 and len(results) == 2720, "Missing gradients")
    with staged_dir(root / "locked") as dest:
        write_csv(dest / "signals.csv", results)
        write_csv(dest / "decisions.csv", decisions)
        np.savez_compressed(dest / "layers.npz", keys=keys, fields=FIELDS, values=np.stack(blocks))
        atomic_json(dest / "audit.json", verified)
        atomic_json(
            dest / "lock.json",
            dict(
                rule=digest(Path(__file__)),
                probe=code,
                design=digest(root / "checks/design.txt"),
                bank=digest(root / "bank/tasks.json"),
                files={p.name: digest(p) for p in dest.iterdir()},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    freeze(p.parse_args().root)
