"""Publish portable result tables, leaving original masks, model checkpoints and machine paths in the run."""

import argparse
from pathlib import Path
import numpy as np

from crisp_qwen.core.io import read, require
from research.t2i.t2i_window_report import export
from research.t2i.t2i_gain_analysis import data
from research.t2i.t2i_isolate_analysis import checked
from research.t2i.t2i_isolate_view import audited
from research.t2i.t2i_isolate_score import by_group
from research.t2i.t2i_isolate_rules import PRIMARY
from research.t2i.t2i_stopping_audit import resample


def ablations(rows):
    """Paired effect of adding a signal. Negative differences favour the first rule."""
    for (span, arm), cases in by_group(rows, ("span", "arm")).items():
        by = {(x["seed"], x["group"], x["method"]): x for x in cases}
        for left, right in (
            (PRIMARY, "isolated_snr"),
            (PRIMARY, "Q2"),
            (PRIMARY, "count80"),
            (PRIMARY, "fixed500"),
            (PRIMARY, "LAR"),
            (PRIMARY, "Q2_block"),
            ("cheap", PRIMARY),
            ("anchored", "count80"),
            ("active80", "count80"),
            ("effective80", "count80"),
            ("median320", "count80"),
            ("rolling_isolated_rank", "rolling_isolated_snr"),
        ):
            vals = []
            diff = []
            products = []
            for (s, g, k), a in by.items():
                if k != left:
                    continue
                b = by[s, g, right]
                vals.append(a["excess"] - b["excess"])
                diff.append(a["step"] - b["step"])
                products.append(g)
            require(len(set(products)) == 4 and len(vals) == 8, "Bad paired comparison")
            v = np.asarray(vals)
            d = np.asarray(diff)
            ci = resample([np.mean(v[np.array(products) == g]) for g in sorted(set(products))])
            yield dict(
                span=span,
                arm=arm,
                method=left,
                reference=right,
                changed=int((d != 0).sum()),
                wins=int((v < -1e-9).sum()),
                ties=int((abs(v) <= 1e-9).sum()),
                **ci,
            )


def footprint(root):
    for arm in ("100", "200", "ema"):
        for tag, m in read(root / arm / "locked/evidence.json")["trajectories"].items():
            s, i = map(int, tag.split("-"))
            job = read(root / "bank/plan.json")[i]
            ema = arm == "ema"
            yield dict(
                arm=arm,
                seed=s,
                group=job["group"],
                device=m["device"],
                seconds=m["wall"] if ema else m["seconds"],
                hook_s=m["ema_s"] if ema else m["probe_seconds"],
                hook_pct=100 * m["ema_s"] / (m["wall"] - m["ema_s"]) if ema else m["overhead_pct"],
                changed_slots=m.get("replacements", ""),
                schedule=" ".join(map(str, m.get("isolated_source_ids", []))),
            )


def publish(root, output):
    output.mkdir(parents=True, exist_ok=True)
    expert = root / "expert"
    a = audited(expert)
    require(a["main"] == 45 and a["fold_products"] == 9, "External comparison not finished")
    meta = audited(root / "analysis")
    require(all(checked(root / k) == v for k, v in meta["scores"].items()), "Score changed")
    tables = {f.stem: data(f) for f in sorted((root / "analysis").glob("*.csv"))}
    for f in sorted(expert.glob("*.csv")):
        tables["expert_" + f.stem] = [
            {k: v for k, v in row.items() if k not in ("archive", "meta")} for row in data(f)
        ]
    tables["ablations"] = list(ablations(tables["iso_selected"]))
    tables["overhead"] = list(footprint(root))
    tables["device"] = [
        q for arm in ("100", "200", "ema") for q in data(root / f"checks/replay-{arm}.csv")
    ]
    for k, v in tables.items():
        require(v, "No rows to export")
        export(output / (k + ".csv"), v)
        print(k, len(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    publish(**vars(p.parse_args()))
