"""Rotate a single support identity out of *optimization* for long uninterrupted blocks."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import random

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import locked, read, require
from research.t2i import t2i_window_train
from research.t2i.t2i_gain_bank import batches, END, BATCH, DENSE
from research.t2i.t2i_gain_train import run
from research.t2i.t2i_window_train import EachStep, dense_records
from research.t2i.t2i_window_select import NEW_SEEDS

SPANS = (100, 200)
CHUNK = SPANS[0]
ROTATE = 5
SCHEDULE_SEED = 20261223


def rotation(job, seed, span, total=END):
    """The first half of each paired interval uses the same source in both arms."""
    require(
        span in SPANS and seed in NEW_SEEDS and job["group"] in DENSE and total % CHUNK == 0,
        "Unsupported isolation panel",
    )
    n = len(job["ids"])
    require(len(set(job["pixels"])) == len(set(job["ids"])) == n, "Non-unique support identity")
    ids = list(range(n))
    random.Random(SCHEDULE_SEED + job["index"]).shuffle(ids)
    shift = NEW_SEEDS.index(seed) * ROTATE
    result = [
        ids[(shift + t // SPANS[-1] + (ROTATE if span == CHUNK and (t // CHUNK) % 2 else 0)) % n]
        for t in range(total)
    ]
    slots = result[::span]
    require(all(a != b for a, b in zip(slots, slots[1:])), "Consecutive blocks collide")
    counts = [slots.count(k) for k in ids]
    require(max(counts) - min(counts) <= 1, "Unbalanced exclusion")
    return result


def order(job, seed, span, sources, total=END):
    """Replace just the forbidden rows, balancing per-template and per-repeat exposure."""
    n = len(job["ids"])
    require(
        set(sources) == set(range(n)) and len(set(Counter(sources).values())) == 1,
        "Unexpected training identity map",
    )
    base = batches(len(sources), seed, total)
    schedule = rotation(job, seed, span, total)
    mapping = [[k for k, v in enumerate(sources) if v == g] for g in range(n)]
    out = []
    for start in range(0, total, CHUNK):
        rng = random.Random(f"{SCHEDULE_SEED}:{job['index']}:{seed}:{start}")
        skip = schedule[start]
        allowed = [i for i in range(n) if i != skip]
        chunk = base[start : start + CHUNK]
        exposure = Counter(sources[i] for batch in chunk for i in batch if sources[i] != skip)
        visits = Counter(i for batch in chunk for i in batch)
        for batch in chunk:
            row = batch.copy()
            for pos, old in enumerate(batch):
                if sources[old] != skip:
                    continue
                # Randomize ties with a local RNG. Refill choices are independent of the trainer RNG.
                g = min(rng.sample(allowed, len(allowed)), key=lambda k: exposure[k])
                eligible = [k for k in mapping[g] if k not in row]
                replacement = min(rng.sample(eligible, len(eligible)), key=lambda k: visits[k])
                row[pos] = replacement
                exposure[g] += 1
                visits[replacement] += 1
            require(len(set(row)) == BATCH and skip not in {sources[i] for i in row}, "Leaked source")
            out.append(row)
    return out


class Isolated(EachStep):
    extra_code = (Path(t2i_window_train.__file__), Path(__file__))

    def __init__(self, *args, span):
        super().__init__(*args)
        self.span = span
        self.conditions = (span,)

    def attach(self, *args):
        super().attach(*args)
        self.base = self.expected
        self.expected = order(self.job, self.seed, self.span, self.sources, self.total)
        self.held = rotation(self.job, self.seed, self.span, self.total)

    def remap(self, position, original):
        if position >= self.total:
            return original  # an unused final prefetch is not an optimizer update
        require(self.active and position >= 0 and list(original) == self.base[position], "Sampler moved")
        return self.expected[position]

    def log(self, values, step):
        super().log(values, step)
        require(self.held[step - 1] not in self.trace[-1]["src"], "Optimizer saw isolated template")


def records(root, job, seed, span):
    """Verifier reads actual source IDs and replays the order independently of the GPU hooks."""
    folder = root / "observations" / f"{seed}-{job['index']}"
    path = root / "research/t2i/t2i_isolate_train.py"
    events, weights, meta = dense_records(
        root, job, seed, order_for=partial(order, job, seed, span), extra_identity=(digest(path), span)
    )
    trace = read(folder / "trace.json")
    src = trace["sources"]
    held = rotation(job, seed, span)
    base = batches(len(src), seed)
    replacements = 0
    for j, (event, u, idx) in enumerate(zip(events, trace["updates"], base)):
        require(held[j] not in event["used"] and held[j] not in u["src"], "Isolation violation")
        for a, b in zip(u["indices"], idx):
            require((a != b) == (src[b] == held[j]), "Changed a permitted sample")
            replacements += int(a != b)
    return (
        events,
        weights,
        dict(
            meta,
            span=span,
            replacements=replacements,
            isolated_source_ids=[job["ids"][k] for k in held[::span]],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("span", type=int, choices=SPANS)
    p.add_argument("index", type=int)
    p.add_argument("seed", type=int, choices=NEW_SEEDS)
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    folder = a.root.resolve() / str(a.span)
    with locked(a.root / "logs" / f"{a.span}-{a.seed}-{a.index}.lock"):
        run(
            folder,
            a.model.absolute(),
            a.index,
            a.seed,
            a.pilot,
            observer_cls=partial(Isolated, span=a.span),
        )
