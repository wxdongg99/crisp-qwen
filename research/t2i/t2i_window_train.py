"""Instrument every real AdamW update. Cache identical endpoints, never train on probes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import locked, read, require
from research.t2i.t2i_gain_bank import END, TIMES, NOISE, batches
from research.t2i.t2i_gain_train import Observer, run
from research.t2i.t2i_resume import fingerprint
from research.t2i.train_t2i_mask import SOURCE_SHA, WEIGHTS


class EachStep(Observer):
    include_full_batches = True
    extra_code = (Path(__file__),)

    def attach(self, *args):
        super().attach(*args)
        require(self.job["dense"], "Only dense cohorts were planned")
        self.schedule = {s: s for s in range(1, self.total + 1)}
        self.measuring = True
        self.previous = None

    def before(self, opt, args, kw):
        self.pre_update = True
        super().before(opt, args, kw)

    def after(self, opt, args, kw):
        self.pre_update = False
        super().after(opt, args, kw)

    def evaluate(self):
        import torch

        if self.pre_update and self.previous is not None:
            require([p._version for p in self.params] == self.versions, "Untracked parameter write")
            if len(self.trace) % 100 == 0:
                require(torch.equal(super().evaluate(), self.previous), "Stale probe cache")
            return self.previous
        fresh = super().evaluate()
        if not self.pre_update:
            self.versions = [p._version for p in self.params]
            self.previous = fresh
        return fresh


def dense_records(root, job, seed, *, order_for=None, extra_identity=()):
    """Check correspondence to the real sampler, every optimizer transition, timer and file."""
    i = job["index"]
    path = root / "observations" / f"{seed}-{i}"
    done = read(path / "done.json")
    files = ("launch.json", "trace.json", "signals.json")
    require(all(digest(path / f) == done["files"][f] for f in files), "Changed training trace")
    launch, trace, data = (read(path / f) for f in files)
    code = [
        digest(root / "research/t2i" / f"t2i_{f}.py") for f in ("gain_train", "gain_bank", "window_train")
    ]
    require(
        launch["key"] == done["key"] == fingerprint([job, seed, END, SOURCE_SHA, *code, *extra_identity])
        and all(r["index"] == i and r["seed"] == seed for r in (launch, trace, data))
        and launch["trainer"] == SOURCE_SHA
        and data["group"] == job["group"]
        and data["ids"] == job["ids"]
        and digest(root / f"bank/{i}.safetensors") == job["sha"]
        and done["steps"]
        == data["step"]
        == done["probes"]
        == len(data["signals"])
        == len(trace["updates"])
        == END
        and WEIGHTS in done["files"]
        and list(map(int, data["weights"])) == list(range(10, END + 1, 10))
        and len(set(data["weights"].values())) == END // 10,
        "Incomplete trajectory",
    )
    n = len(job["ids"])
    sources = trace["sources"]
    require(
        len(sources) == len(job["files"]) - 1
        and set(sources) == set(range(n))
        and len(set(Counter(sources).values())) == 1,
        "Unexpected repeats",
    )
    skipped = 0
    previous = None
    order = batches(len(sources), seed) if order_for is None else order_for(sources)
    require(len(order) == END, "Incomplete sampler plan")
    for s, (event, batch, ids) in enumerate(zip(data["signals"], trace["updates"], order), 1):
        used = sorted(set(sources[k] for k in ids))
        require(
            batch["indices"] == ids
            and batch["src"] == [sources[k] for k in ids]
            and used == event["used"]
            and batch["step"] == event["step"] == event["end"] == s
            and len(batch["t"]) == 4
            and 1 <= min(batch["t"]) <= max(batch["t"]) <= 1000
            and event["batch_before"] == batch["mse"] > 0
            and event["batch_after"] > 0
            and event["delta"] > 0
            and event["total_seconds"] >= event["seconds"] > 0
            and (previous is None or previous == event["before"]),
            "Broken AdamW transition",
        )
        values = np.asarray([event["before"], event["after"]])
        require(
            values.shape == (2, len(NOISE), n, len(TIMES))
            and np.isfinite(values).all()
            and (values > 0).all(),
            "Bad probe",
        )
        skipped += len(used) == n
        previous = event["after"]
    extra = sum(e["total_seconds"] for e in data["signals"])
    base = done["train_seconds"] - extra
    require(base > 0, "Timer mismatch")
    return (
        data["signals"],
        data["weights"],
        dict(
            device=launch["device"],
            probes=END,
            skipped=skipped,
            seconds=done["train_seconds"],
            probe_seconds=extra,
            base_seconds=base,
            overhead_pct=100 * extra / base,
            receipt=digest(path / "done.json"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    with locked(a.root / "logs" / f"{a.seed}-{a.index}.lock"):
        run(a.root.resolve(), a.model.absolute(), a.index, a.seed, a.pilot, observer_cls=EachStep)
