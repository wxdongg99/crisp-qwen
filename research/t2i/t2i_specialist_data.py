"""Lock the actual prior input ordering, 300-step state and per-seed reference traces."""

import argparse
from pathlib import Path
import json
import os
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import read, atomic_json, require
from research.t2i.train_t2i_mask import SOURCE_SHA, TRAINER, WEIGHTS, verify
from research.t2i.t2i_split_render import SEEDS, BATCH
from research.t2i.t2i_split_score import check, names, read_code


def prepare_training(s, v, a, r):
    prev = read(a / "inputs/plan.json")
    states = {**read(s / "checks/states-lab.json"), **read(s / "checks/states-company.json")}
    vstates = read(v / "checks/states.json")
    require(len(prev) == 28 and SOURCE_SHA == digest(TRAINER), "input drift")
    rows = []
    for k, root in enumerate([s, v]):
        p = read(root / "protocol.json")
        require(SOURCE_SHA == p["official"] and p["seed"] == 23, "trainer")
        for folder in [s / "inputs/panel"] if k == 0 else [v / "panels" / name for name in p["panels"]]:
            meta, groups = verify(folder, "repeat")
            for g, batch in groups.items():
                task = next(q for q in prev if q["group"] == g)
                w = task["weights"]["300"]
                key = f"weights/300/{g}/{WEIGHTS}"
                state = states[key] if not k else vstates[f"{g}/300"]
                require(
                    w == state["weight"] == digest(root / key)
                    and task["panel"] == digest(folder / "manifest.json"),
                    "wrong state",
                )
                dest = r / "inputs/split" / g
                dest.mkdir(parents=True, exist_ok=False)
                for im in batch:
                    os.link(folder / "repeat" / im["file_name"], dest / im["file_name"])
                (dest / "metadata.jsonl").write_text("".join(json.dumps(b) + "\n" for b in batch))
                require(len(batch) % 4 == 0 and len(set(b["text"] for b in batch)) == 1, "bucket")
                files = {x.name: digest(x) for x in dest.iterdir()}
                rows.append(
                    dict(
                        index=task["index"],
                        group=g,
                        source=root.name,
                        optimizer=state["optimizer"],
                        weight=w,
                        panel=task["panel"],
                        files=files,
                    )
                )
    rows.sort(key=lambda x: x["index"])
    require([r["index"] for r in rows] == list(range(28)), "labels")
    (r / "plan").mkdir(exist_ok=True)
    atomic_json(r / "plan/tasks.json", rows)


def prepare_sampling(s, v, a, r):
    prior = read(a / "inputs/plan.json")
    audit = read(a / "report/audit.json")
    dest = r / "conditions"
    dest.mkdir(exist_ok=False)
    jobs = []
    for row, task in zip(prior, read(r / "plan/tasks.json")):
        i = row["index"]
        require(
            i == task["index"] and row["group"] == task["group"] and row["panel"] == task["panel"],
            "Mixed tasks",
        )
        src = a / "inputs" / row["file"]
        weight = (s if row["kind"] == "sweep" else v) / "weights/300" / row["group"] / WEIGHTS
        require(
            digest(src) == row["sha"] and digest(weight) == row["weights"]["300"] == task["weight"],
            "Changed sampling conditions",
        )
        d = dest / str(i)
        d.mkdir()
        os.link(src, d / "text.pt")
        os.link(weight, d / WEIGHTS)
        for mode, (_, count) in SEEDS.items():
            for j, key in enumerate(names(row, mode, count)):
                folder = a / "results" / key
                b = check(folder, row, mode, j * BATCH, read_code(a))
                require(
                    digest(folder / "run.json") == audit["batches"][key]["run"]
                    and b["times"] == audit["times"],
                    "Unpaired sampling",
                )
                jobs.append(
                    dict(
                        index=i,
                        group=row["group"],
                        key=key,
                        mode=mode,
                        device=b["device"],
                        seeds=b["seeds"],
                        weight=task["weight"],
                        prompt=row["sha"],
                        initial=b["trace"]["initial"],
                        anchor=b["trace"]["300"],
                        control=b["trace"]["A"],
                    )
                )
    require(len(jobs) == 168, "Unpaired batches")
    atomic_json(dest / "jobs.json", dict(times=audit["times"], jobs=jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sweep", "transfer", "prior", "root"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare_training(a.sweep, a.transfer, a.prior, a.root)
    prepare_sampling(a.sweep, a.transfer, a.prior, a.root)
