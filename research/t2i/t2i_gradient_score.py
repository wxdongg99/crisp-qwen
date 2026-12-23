"""Score immutable gradient choices. Only this second stage can access reference curves."""

from pathlib import Path
from collections import defaultdict
import argparse
import numpy as np
from scipy.stats import rankdata
from crisp_qwen.core.io import read, require, write_csv, atomic_json
from crisp_qwen.core.hashing import digest
from research.t2i.t2i_loss_panel import csv_rows, Archive
from research.t2i.t2i_loss_position import locked
from research.t2i.t2i_gradient_select import PRIMARY, LEVELS


def verify(root):
    dest = root / "locked"
    info = read(dest / "lock.json")
    require(
        info["rule"] == digest(Path(__file__).with_name("t2i_gradient_select.py"))
        and info["bank"] == digest(root / "bank/tasks.json")
        and info["design"] == digest(root / "checks/design.txt")
        and all(digest(dest / k) == v for k, v in info["files"].items()),
        "Unsealed decisions",
    )
    return digest(dest / "lock.json")


def truth(root, loss, dense):
    verify(root)
    lar = locked(loss / "panel", loss / "locked")
    records = read(loss / "report/replay.json")
    require(records["seeds"] == [600000, 610000, 620000, 630000], "Changed noise panel")
    archive = Archive(dense)
    cases = [v["group"] for v in read(archive.file("plan.json"))["cases"]]
    for job in read(root / "bank/tasks.json"):
        g = job["group"]
        if job["dense"]:
            rec = read(archive.file(f"heldout/{cases.index(g)}.json"))
            rows = [x for x in rec["results"] if x["kind"] == "replay"]
            interval = 10
            sizes = (3, 4)
            ref = lar["replay"][g]
        else:
            f = loss / "repeat" / (g.replace("/", "-") + ".json")
            require(digest(f) == records["sha"][g], "Changed replay bank")
            rec = read(f)
            require(
                rec["seeds"] == records["seeds"] and not (set(rec["ids"]) & set(job["ids"])),
                "Wrong validation split",
            )
            rows = rec["results"]
            interval = 100
            sizes = (4, 3, 4)
            ref = lar["original"][g]
        rows = sorted((x for x in rows if x["step"] >= 200), key=lambda x: x["step"])
        require(
            rec["group"] == g
            and [x["step"] for x in rows] == list(range(200, 1001, interval))
            and all(x["weight"] == job["weights"][str(x["step"])] for x in rows),
            "Unexpected trajectory",
        )
        y = np.array([x["loss"] for x in rows])
        require(y.shape[1:] == sizes and np.isfinite(y).all() and (y > 0).all(), "Invalid scores")
        yield (
            ("dense" if job["dense"] else "original", g),
            {r["step"]: m for r, m in zip(rows, y.reshape(len(rows), -1, 4).mean(1))},
            ref["layer_screen"],
        )


def assess(choices, curves):
    outcomes = []
    for row in choices:
        panel, g = row["panel"], row["group"]
        selected = int(row["selected"])
        loss = {s: v.mean() for s, v in curves[panel, g].items()}
        best = min(loss, key=loss.get)
        gap = 100 * (loss[selected] / loss[best] - 1)
        outcomes.append(
            dict(
                panel=panel,
                group=g,
                method=row["method"],
                selected=selected,
                cost=int(row["cost"]),
                trigger=int(row["trigger"]),
                best=best,
                error=selected - best,
                mse=loss[selected],
                minimum=loss[best],
                excess=gap,
                vs500=gap - 100 * (loss[500] / loss[best] - 1),
            )
        )
    return outcomes


def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        panel = r["panel"]
        category = r["group"].split("/")[0]
        by[panel, r["method"]].append(r)
        if panel == "original":
            by[category, r["method"]].append(r)
            by["source10" if category in ("grid", "leather") else "transfer18", r["method"]].append(r)
    for (label, method), values in sorted(by.items()):
        x = np.array([r["excess"] for r in values])
        e = np.array([r["error"] for r in values])
        n = len(x)
        v = np.array([r["vs500"] for r in values])
        yield dict(
            scope=label,
            method=method,
            n=n,
            mean_pct=x.mean(),
            median_pct=np.median(x),
            p90_pct=np.percentile(x, 90),
            max_pct=x.max(),
            within2=int((x <= 2).sum()),
            within5=int((x <= 5).sum()),
            exact=int((e == 0).sum()),
            within100=int((abs(e) <= 100).sum()),
            early=int((e < 0).sum()),
            late=int((e > 0).sum()),
            vs500=v.mean(),
            wins=int((v < -1e-9).sum()),
            ties=int((abs(v) <= 1e-9).sum()),
            mse=np.mean([r["mse"] for r in values]),
            mean_step=np.mean([r["selected"] for r in values]),
            mean_cost=np.mean([r["cost"] for r in values]),
            alarms=sum(r["trigger"] for r in values),
            meets=int(x.mean() <= 2 and (x <= 5).mean() >= 0.9),
        )


def correlation(x, y):
    a = x.ravel() - x.mean()
    b = y.ravel() - y.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / scale) if scale > 1e-12 else None


def adjusted(x):
    """Within-trajectory ranks, subtract the common time profile in each product."""
    a = rankdata(x, axis=1)
    return a - a.mean(0)


def alignment(rows, curves):
    lookup = {(r["panel"], r["group"], int(r["step"]), int(r["t"])): r for r in rows}
    blocks = {"all": list(range(4)), **{str(t): [i] for i, t in enumerate(LEVELS)}}
    for panel in ("original", "dense"):
        labels = sorted(g for p, g in curves if p == panel)
        products = np.array([g.split("/")[0] if panel == "original" else "dense" for g in labels])
        times = list(curves[panel, labels[0]])
        val = np.array([[curves[panel, g][s] for s in times] for g in labels])
        for metric in (
            "gain",
            "normalized",
            "cos",
            "conflict",
            "rank",
            "early_cos",
            "mid_cos",
            "late_cos",
            "proxy",
        ):
            mat = np.array(
                [[[float(lookup[panel, g, s, t][metric]) for t in LEVELS] for s in times] for g in labels]
            )
            for b, ids in blocks.items():
                signal = mat[:, :, ids].mean(2)
                for h in [1] if panel == "original" else [1, 3, 5]:
                    for name, y in (("total", val.mean(2)), ("same", val[:, :, ids].mean(2))):
                        if name == "same" and b == "all":
                            continue
                        target = np.log(y[:, :-h] / y[:, h:])
                        for op, x in (
                            ("level", signal[:, :-h]),
                            ("change", np.diff(signal, axis=1)[:, :-h]),
                        ):
                            outcome = target[:, int(op == "change") :]
                            co = []
                            for p in np.unique(products):
                                mask = products == p
                                c = correlation(adjusted(x[mask]), adjusted(outcome[mask]))
                                if c is not None:
                                    co.append(c)
                            yield dict(
                                panel=panel,
                                signal=metric,
                                t=b,
                                lead=h * (100 if panel == "original" else 10),
                                target=name,
                                variant=op,
                                r=np.mean(co) if co else None,
                                positive=sum(k > 0 for k in co),
                                products=len(co),
                            )


def finite(root):
    for job in read(root / "bank/tasks.json"):
        n = len(job["ids"])
        for s in job["weights"]:
            f = root / "raw" / str(job["index"]) / s / "data.npz"
            with np.load(f, allow_pickle=False) as data:
                gram = data["gram"].astype(float).sum((1, 2))
                for name in ("trial", "half"):
                    if name not in data:
                        continue
                    loss, after, own, lr = np.moveaxis(data[name].astype(float), 2, 0)
                    predict = lr * gram[:, np.arange(n), (np.arange(n) + 1) % n]
                    observed = np.roll(loss, -1, axis=1) - after
                    for i, t in enumerate(LEVELS):
                        yield dict(
                            panel="dense" if job["dense"] else "original",
                            group=job["group"],
                            step=s,
                            t=t,
                            delta=0.05 if name == "trial" else 0.025,
                            n=n,
                            predicted=predict[i].mean(),
                            observed=observed[i].mean(),
                            matches=int((np.sign(predict[i]) == np.sign(observed[i])).sum()),
                            self_better=int((own[i] < loss[i]).sum()),
                            other_better=int((observed[i] > 0).sum()),
                            r=correlation(predict[i], observed[i]),
                        )


def run(root, loss, dense, out):
    seal = verify(root)
    choices = csv_rows(root / "locked/decisions.csv")
    signals = csv_rows(root / "locked/signals.csv")
    curves = {}
    table = []
    for (p, g), curve, lar in truth(root, loss, dense):
        curves[p, g] = curve
        for name, k in (("fixed500", 500), ("LAR", lar)):
            choices.append(dict(panel=p, group=g, method=name, selected=k, cost=k, trigger=0))
        for s, v in curve.items():
            table.append(
                dict(panel=p, group=g, step=s, mse=v.mean(), **{f"t{t}": m for t, m in zip(LEVELS, v)})
            )
    result = assess(choices, curves)
    summary = list(aggregate(result))
    out.mkdir(parents=True, exist_ok=True)
    for k, rows in (
        ("loss", table),
        ("selected", result),
        ("summary", summary),
        ("lead", list(alignment(signals, curves))),
        ("finite", list(finite(root))),
    ):
        write_csv(out / f"{k}.csv", rows)
    require(verify(root) == seal, "Choices changed")
    atomic_json(
        out / "score.json",
        dict(seal=seal, primary=PRIMARY, files={f.name: digest(f) for f in out.glob("*.csv")}),
    )
    for x in summary:
        if x["method"] in ("fixed500", "LAR", PRIMARY) and x["scope"] in (
            "original",
            "dense",
            "transfer18",
        ):
            print(x["scope"], x["method"], x["mean_pct"], x["within5"], x["n"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "loss", "dense", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
