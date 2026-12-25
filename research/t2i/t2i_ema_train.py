"""Exact per-step FP32 parameter EMA. Never install the EMA in the live training model."""

import argparse
from pathlib import Path
from collections import Counter
import math

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require, locked, atomic_json, staged_dir, read
from research.t2i.t2i_gain_train import Observer, run
from research.t2i.t2i_gain_bank import DENSE, batches, END
from research.t2i.t2i_resume import fingerprint
from research.t2i.t2i_window_select import NEW_SEEDS
from research.t2i.train_t2i_mask import WEIGHTS, SOURCE_SHA
from research.t2i.t2i_ema import DECAY, Shadow, factor_names

SHADOW = "ema_fp32.safetensors"
STATS = "ema.json"


def budget(job):
    require(job["group"] in DENSE, "Unexpected group")
    return 1500 if job["group"] == "pcb1/melt" else END


class Average(Observer):
    extra_code = (Path(__file__), Path(__file__).with_name("t2i_ema.py"))
    conditions = (DECAY,)
    extra_files = (STATS,)

    def attach(self, *args):
        super().attach(*args)
        self.schedule = {}
        self.measuring = False
        self.shadow = Shadow(self.params)
        self.ema_files = {}
        self.events = []
        self.names = factor_names(self.net, self.params)

    def after(self, opt, args, kw):
        import torch

        s = len(self.trace) + 1
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        self.shadow.update(s)
        end.record()
        self.events.append((start, end))

    def export(self, fp32):
        return {
            k: (v if fp32 else v.to(p.dtype)).cpu().contiguous()
            for k, v, p in zip(self.names, self.shadow.values, self.params)
        }

    def checkpoint_extra(self, tmp, step):
        from safetensors.torch import save_file

        require(step == self.shadow.step, "Wrong EMA checkpoint")
        save_file(self.export(True), str(tmp / SHADOW), metadata=dict(step=str(step), decay=str(DECAY)))

    def log(self, values, step):
        from safetensors.torch import save_file

        require(self.shadow.step == step, "EMA cadence changed")
        if step % self.steps == 0:
            with staged_dir(self.folder / "ema" / str(step)) as d:
                save_file(self.export(False), str(d / WEIGHTS), metadata=self.meta)
                self.ema_files[str(step)] = digest(d / WEIGHTS)
        super().log(values, step)

    def flush(self, s):
        import torch

        super().flush(s)
        torch.cuda.synchronize()
        atomic_json(
            self.folder / STATS,
            dict(
                seed=self.seed,
                index=self.job["index"],
                step=s,
                decay=DECAY,
                sha=self.ema_files,
                ms=[start.elapsed_time(end) for start, end in self.events],
            ),
        )


def ema_records(root, job, seed):
    i = job["index"]
    total = budget(job)
    p = root / "observations" / f"{seed}-{i}"
    receipt = read(p / "done.json")
    files = ("launch.json", "trace.json", "signals.json", STATS)
    require(all(digest(p / k) == receipt["files"][k] for k in files), "Changed EMA records")
    launch, trace, raw, ema = [read(p / k) for k in files]
    code = [
        digest(root / "research/t2i" / f"t2i_{f}.py") for f in ("gain_train", "gain_bank", "ema_train")
    ]
    # Historic snapshots predate the shared EMA implementation.
    helper = root / "research/t2i/t2i_ema.py"
    if helper.exists():
        code.append(digest(helper))
    check = fingerprint([job, seed, total, SOURCE_SHA, *code, DECAY])
    require(
        launch["key"] == receipt["key"] == check
        and launch["trainer"] == SOURCE_SHA
        and all(x["index"] == i and x["seed"] == seed for x in (launch, trace, raw, ema))
        and raw["ids"] == job["ids"]
        and digest(root / f"bank/{i}.safetensors") == job["sha"]
        and raw["step"]
        == ema["step"]
        == receipt["steps"]
        == len(trace["updates"])
        == len(ema["ms"])
        == total
        and ema["decay"] == DECAY
        and all(math.isfinite(x) and x >= 0 for x in ema["ms"])
        and sum(ema["ms"]) > 0
        and not raw["signals"],
        "Bad EMA identity or cadence",
    )
    src = trace["sources"]
    require(
        len(src) == len(job["files"]) - 1
        and set(src) == set(range(len(job["ids"])))
        and len(set(Counter(src).values())) == 1,
        "Incorrect EMA training split",
    )
    for s, (ids, v) in enumerate(zip(batches(len(src), seed, total), trace["updates"]), 1):
        require(
            v["step"] == s
            and ids == v["indices"]
            and v["src"] == [src[k] for k in ids]
            and math.isfinite(v["mse"])
            and v["mse"] > 0
            and len(v["t"]) == 4
            and 1 <= min(v["t"]) <= max(v["t"]) <= 1000,
            "Unpaired raw and EMA sampling",
        )
    for table in (raw["weights"], ema["sha"]):
        require(
            list(map(int, table)) == list(range(10, total + 1, 10))
            and len(set(table.values())) == len(table),
            "Missing EMA pair",
        )
    require(all(ema["sha"][k] != h for k, h in raw["weights"].items()), "Wrong EMA copy")
    return (
        raw["weights"],
        ema["sha"],
        dict(
            receipt=digest(p / "done.json"),
            steps=total,
            decay=DECAY,
            updates=len(ema["ms"]),
            device=launch["device"],
            wall=receipt["train_seconds"],
            ema_s=sum(ema["ms"]) / 1000,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("seed", type=int, choices=NEW_SEEDS)
    a = parser.parse_args()
    with locked(a.root / f"logs/ema-{a.seed}-{a.index}.lock"):
        run(
            a.root.resolve(),
            a.model.absolute(),
            a.index,
            a.seed,
            observer_cls=Average,
            total_steps=budget(read(a.root / "bank/plan.json")[a.index]),
        )
