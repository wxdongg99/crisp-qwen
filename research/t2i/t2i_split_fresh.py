"""Post-hoc check: compare only identical seed pairs that are not close to training templates."""

import argparse
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

from crisp_qwen.core.io import read, require, write_csv, atomic_json
from research.t2i.t2i_split_render import ARMS, SEEDS
from research.t2i.t2i_split_score import read_code, reference, gallery
from research.t2i.t2i_split_table import read_rows


def keep(a, b, scale):
    require(a["seed"] == b["seed"], "Pair mismatch")
    return all(
        v["usable"] and not v["exact"] and v["closest_iou"] < 0.8 and (not scale or v["similarity"] < 0.8)
        for v in (a, b)
    )


def compare(a, c, refs, scale):
    require(len(a) == len(c), "Unbalanced arms")
    pairs = [pair for pair in zip(a, c) if keep(*pair, scale)]
    if not pairs:
        return dict(n=0, delta_iou=None, delta_match=None, delta_fine=None, both=None)

    def score(group):
        return np.array(
            [
                np.mean([v["held_iou"] for v in group]),
                np.mean([v["held"] for v in group]),
                wasserstein_distance([v["fine"] for v in group], [v["fine"] for v in refs]),
            ]
        )

    first, second = map(score, zip(*pairs))
    iou, matched, detail = second - first
    return dict(
        n=len(pairs),
        delta_iou=iou,
        delta_match=matched,
        delta_fine=detail,
        both=int(iou > 0 and detail < 0),
    )


def run(root, sweep, transfer, out):
    records = []
    areas = {p: {} for p in SEEDS}
    for job in read(root / "inputs/plan.json"):
        g = job["group"]
        _, _, truth = gallery(*reference(job, sweep, transfer))
        for mode in SEEDS:
            arms, _, _ = read_rows(root, job, mode, read_code(root))
            areas[mode][g] = dict(
                real=[v["area_pct"] for v in truth[g]],
                **{k: [round(r["area_pct"], 7) for r in arms[k]] for k in ARMS},
            )
            for base in ("A", "B"):
                for scale in (False, True):
                    records.append(
                        dict(
                            panel=mode,
                            group=g,
                            base=base,
                            filter="both" if scale else "native",
                            **compare(arms[base], arms["C"], truth[g], scale),
                        )
                    )
    write_csv(out / "fresh.csv", records)
    atomic_json(out / "area.json", areas)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "sweep", "transfer", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
