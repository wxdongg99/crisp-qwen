"""Join training-only probes and independent validation scores strictly by trajectory and weight."""

from pathlib import Path
import argparse
import csv
import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require, read, write_csv, atomic_json
from research.t2i.t2i_dense_analysis import trace, layer_grid
from research.t2i.t2i_dense_probe import collapse
from research.t2i.t2i_lar import series
from research.t2i.t2i_validation import TIMES
from research.t2i.train_t2i_mask import WEIGHTS

SIGMA = ("875", "625", "375", "125")
BANDS = ((0, 9), (10, 21), (22, 31))
AUX = (
    "lar",
    "fg_lar",
    "rank",
    "clean_rank",
    "ba_rank",
    "norm",
    "first",
    "cos",
    "pooled",
    *("cos_" + s for s in SIGMA),
    *("clean_" + s for s in SIGMA),
    *("ba_rank_" + j for j in "qkvo"),
)
FINE = tuple(f"b{i:02d}_{j}_{s}" for i in range(32) for j in "qkvo" for s in SIGMA)


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class Archive:
    def __init__(self, root):
        self.root = root
        pairs = [r.split(maxsplit=1) for r in (root / "SHA256SUMS").read_text().splitlines()]
        self.files = {str(Path(p)): h for h, p in pairs}
        self.used = {}

    def file(self, rel):
        f = self.root / rel
        require(self.files.get(rel) == digest(f), f"Changed archived input: {rel}")
        self.used[rel] = self.files[rel]
        return f


def features(row):
    mat = layer_grid(row["layers"])
    values = collapse(mat, BANDS)
    ranks = np.array([layer["rank"] for layer in row["layers"]]).reshape(32, 4)
    changes = row["changes"]
    cos = changes["cos"] if changes else [np.nan] * 4
    aux = [
        row["lar"],
        row["fg_lar"],
        row["rank"],
        row["clean_rank"],
        ranks.mean(),
        np.sqrt(sum(layer["energy"] for layer in row["layers"])),
        np.mean([layer["p"][0] for layer in row["layers"]]),
        np.mean(cos),
        changes["pooled"] if changes else np.nan,
        *cos,
        *row["clean"],
        *ranks.mean(0),
    ]
    require(np.isfinite(mat).all() and len(aux) == len(AUX), "Incomplete probe")
    return (*values, *AUX, *FINE), np.r_[list(values.values()), aux, mat.ravel()]


def transfer_draws(transfer):
    rows = {}
    ids = read(transfer.file("post/ids.json"))
    for tag in ("a", "b"):
        f = transfer.file(f"checks/after-{tag}.csv")
        receipt = read(transfer.file(f"checks/after-{tag}.json"))
        lines = csv_rows(f)
        require(digest(f) == receipt["checksum"] and len(lines) == receipt["samples"], "Bad draw receipt")
        for r in lines:
            g, s = r["group"], int(r["step"])
            if not s:
                continue
            key = (g, s)
            if key not in rows:
                rows[key] = (r["weight"], np.full((3, 4), np.nan))
            sha, array = rows[key]
            i = ids[g].index(int(r["index"]))
            j = TIMES.index(int(r["time"]))
            require(sha == r["weight"] and np.isnan(array[i, j]), "Duplicate draw or changed weight")
            array[i, j] = float(r["val_loss"])
    return rows


def extended_ranges(m, v, groups, values, dense_groups, dense_draws):
    """Sensitivity to the lower search boundary, kept separate from the original policy comparison."""
    original = {}
    for r in csv_rows(v.file("report/post_validation.csv")):
        original.setdefault(r["group"], {})[int(r["step"])] = float(r["val_loss"])
    for f in sorted(m.root.glob("staging/*-1000/train/*/*/validation.csv")):
        name = "/".join(f.parts[-3:-1])
        require(name not in original, "Duplicate trajectory")
        rows = csv_rows(m.file(str(f.relative_to(m.root))))
        original[name] = {int(r["step"]): float(r["val_loss"]) for r in rows}
    require(set(groups) == set(original), "Incomplete extended series")
    for name, scored in zip(groups, values):
        require(
            sorted(original[name]) == list(range(0, 1001, 100))
            and np.allclose(
                [original[name][s] for s in range(200, 1001, 100)], scored, rtol=0, atol=1e-10
            ),
            "Range changed",
        )
    for tag, keys, grid, mat in [
        (
            "original",
            groups,
            np.arange(100, 1001, 100),
            np.array([[original[g][s] for s in range(100, 1001, 100)] for g in groups]),
        ),
        ("replay", dense_groups, np.arange(10, 1001, 10), np.array(dense_draws).mean((2, 3))),
    ]:
        for g, loss in zip(keys, mat):
            j = np.flatnonzero(grid >= 200)[np.argmin(loss[grid >= 200])]
            yield dict(
                panel=tag,
                group=g,
                begin=grid[0],
                minimum_step=grid[loss.argmin()],
                minimum=loss.min(),
                policy_step=grid[j],
                policy_minimum=loss[j],
                extra_pct=100 * (loss[j] / loss.min() - 1),
                first_loss=loss[0],
            )


def collect(lar, sweep, transfer, dense, draws, out):
    archives = [Archive(path) for path in (lar, sweep, transfer, dense)]
    archive, m, v, d = archives
    locked = read(archive.file("sealed/lock.json"))
    earlier = read(archive.file("sealed/predictions.json"))
    require(
        locked["predictions"] == digest(archive.file("sealed/predictions.json")), "Policy file changed"
    )
    old = csv_rows(archive.file("results/outcomes.csv"))
    index = {(r["group"], int(r["step"])): (r["weight"], float(r["val_loss"])) for r in old}
    require(len(index) == len(old) == 252, "Unexpected legacy decisions")
    raw = transfer_draws(v)
    primary = read(m.file("protocol.json"))
    trans = read(v.file("protocol.json"))
    vref = {
        (r["group"], int(r["step"])): float(r["val_loss"])
        for r in csv_rows(v.file("report/post_validation.csv"))
    }
    mref = {
        (r["group"], int(r["step"])): float(r["val_loss"]) for r in csv_rows(m.file("stats/panel.csv"))
    }
    groups = sorted(locked["probes"])
    require(
        len(groups) == 28 and sorted(primary["labels"] + trans["labels"]) == groups, "Missing products"
    )
    plan = read(d.file("plan.json"))
    require(tuple(map(tuple, plan["block_bands"])) == BANDS, "Layer bands changed")
    audit = []
    draw_sha = {}
    matrices = []
    values = []
    samples = []
    for g in groups:
        f = archive.file("probes/" + g.replace("/", "-") + ".json")
        record = read(f)
        require(digest(f) == locked["probes"][g] and record["group"] == g, "Probe mismatch")
        series(record)
        is_sweep = g in primary["labels"]
        if is_sweep:
            f = draws / (g.replace("/", "-") + ".json")
            draw_sha[g] = digest(f)
            q = read(f)
            require(
                q["group"] == g
                and q["ids"] == primary["validation"][g]
                and q["panel"] == primary["panel"],
                "Bad replay",
            )
            for r in q["results"]:
                raw[g, r["step"]] = (r["weight"], np.asarray(r["loss"]))
        data = []
        obs = []
        scores = []
        for r in record["rows"][1:]:
            s = r["step"]
            actual = (sweep if is_sweep else transfer) / "weights" / str(s) / g / WEIGHTS
            sha, y = raw[g, s]
            require(
                r["weight"] == sha == digest(actual) and y.shape == (3, 4) and np.isfinite(y).all(),
                "Misaligned training and validation",
            )
            names, x = features(r)
            data.append(x)
            obs.append(y)
            if s >= 200:
                weight, ref = index[g, s]
                require(
                    weight == sha and abs((mref if is_sweep else vref)[g, s] - ref) < 1e-10,
                    "Score mismatch",
                )
                if not is_sweep:
                    require(abs(y.mean() - ref) < 1e-10, "Transfer loss cannot be reproduced")
                scores.append(ref)
                audit.append(
                    dict(
                        group=g,
                        step=s,
                        weight=sha,
                        archived=ref,
                        replayed=y.mean(),
                        relative_error=y.mean() / ref - 1,
                    )
                )
        matrices.append(data)
        samples.append(obs)
        values.append(scores)
    require(len(names) == len(set(names)), "Nonunique signals")
    arrays = dict(
        names=names,
        groups=groups,
        features=matrices,
        loss=values,
        draws=np.array(samples)[:, 1:],
        old=[earlier[g]["joint"] or 1000 for g in groups],
    )
    dense_labels = []
    dense_x = []
    dense_y = []
    for i, case in enumerate(plan["cases"]):
        g = case["group"]
        for s in range(100, 1001, 100):
            d.file(f"traces/probes/{g.replace('/', '-')}-{s}.json")
        held = read(d.file(f"heldout/{i}.json"))
        require(held["group"] == g, "Unpaired dense replay")
        results = {r["step"]: r for r in held["results"] if r["kind"] == "replay"}
        require(len(results) == 100, "Missing dense steps")
        dx = []
        dy = []
        for r in trace(dense, g)[1:]:
            s = r["step"]
            test = results[s]
            y = np.array(test["loss"])
            stage = d.file(f"traces/weights/{g}/{s}/stage.json")
            require(
                test["weight"] == r["weight"] == read(stage)["sha"]
                and abs(y.mean() - test["mse"]) < 1e-10,
                "Wrong dense observation",
            )
            fields, x = features(r)
            require(fields == names and y.shape == (3, 4), "Dense feature layout mismatch")
            dx.append(x)
            dy.append(y)
        dense_labels.append(g)
        dense_x.append(dx)
        dense_y.append(dy)
    arrays.update(dense_groups=dense_labels, dense_features=dense_x, dense_draws=dense_y)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "ranges.csv", list(extended_ranges(m, v, groups, values, dense_labels, dense_y)))
    # Before 200 the signals are available but outside the locked forecast comparison.
    write_csv(
        out / "warmup.csv", [dict(group=g, **dict(zip(SIGMA, raw[g, 100][1].mean(0)))) for g in groups]
    )
    np.savez_compressed(out / "panel.npz", **arrays)
    write_csv(out / "validation.csv", audit)
    atomic_json(
        out / "evidence.json",
        dict(
            inputs={a.root.name: a.used for a in archives},
            replay=draw_sha,
            panel=digest(out / "panel.npz"),
        ),
    )
    print(len(groups), len(names), len(audit), np.shape(dense_x))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("lar", "sweep", "transfer", "dense", "draws", "out"):
        p.add_argument(arg, type=Path)
    collect(**vars(p.parse_args()))
