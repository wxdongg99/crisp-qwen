"""Join the two new studies and independent audit into a self-contained offline viewer."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image
from crisp_qwen.core.io import read, require, atomic_text
from crisp_qwen.core.hashing import digest, hash_bytes
from research.t2i.t2i_isolate_seal import jobs
from research.t2i.t2i_isolate_train import SPANS
from research.t2i.t2i_isolate_score import by_group
from research.t2i.t2i_window_select import NEW_SEEDS

METHODS = {
    "fixed500": "固定 500",
    "fixed250": "固定 250",
    "count80": "80 × 张数",
    "count100": "100 × 张数",
    "active80": "80 × 可训练张数",
    "median320": "模板曝光中位数 ≥320",
    "effective80": "80 × 曝光有效张数",
    "Q2": "上轮 Q2",
    "old_rank_Q2": "上轮秩门槛＋Q2",
    "LAR": "分层 LAR",
    "isolated_gain": "隔离累计收益",
    "isolated_snr": "隔离信噪比",
    "isolated_rank": "隔离信噪比＋连续秩",
    "no_batch": "不要求批内改善",
    "anchored": "80n 附近看隔离信号",
    "rolling_isolated_rank": "跨轮换滚动＋连续秩",
    "rolling_isolated_snr": "跨轮换滚动信噪比",
    "first_warning": "单次预警",
    "batch_gap": "隔离与批内收益之比",
    "absolute": "绝对降幅信噪比",
    "log_snr": "对数降幅信噪比",
    "cheap": "四段轻量信噪比",
    "cheap_sign": "轻量累计收益",
    "Q2_block": "仅在隔离期末看 Q2",
    "fixed500_block": "靠近 500 的期末",
    "count80_block": "靠近 80n 的期末",
}


def clean(x):
    if isinstance(x, (np.integer, np.floating)):
        x = x.item()
    if isinstance(x, float):
        return int(x) if x.is_integer() else round(x, 10)
    return None if x == "" else x


def pick(q, keys):
    # Numeric method IDs parsed from CSV must still match the string values in <select>.
    return {k: str(clean(q[k])) if k == "method" else clean(q[k]) for k in keys}


def originals(root, job):
    """Embed the original training PNGs unchanged. No held validation mask in the viewer."""
    sources = {}
    for f in sorted((root / "inputs/split" / job["group"]).glob("*.png")):
        with Image.open(f) as image:
            pixels = np.asarray(image)
        key = hash_bytes((pixels[..., 0] if pixels.ndim == 3 else pixels) > 0)
        require(key in job["pixels"] and digest(f) == job["files"][f.name], "Unknown source")
        if key not in sources:
            sources[key] = base64.b64encode(f.read_bytes()).decode()
    require(len(sources) == len(job["ids"]), "Incomplete thumbnails")
    return dict(zip(job["ids"], [sources[k] for k in job["pixels"]]))


def audited(folder):
    record = read(folder / "audit.json")
    require(all(digest(folder / key) == h for key, h in record["files"].items()), "Changed evidence")
    return record


def curves_for(path):
    from research.t2i.t2i_gain_analysis import data

    return {
        key: [[clean(q["step"]), clean(q["mse"])] for q in sorted(block, key=lambda v: v["step"])]
        for key, block in by_group(data(path / "report/loss.csv"), ["seed", "group"]).items()
    }


def content(root, old):
    from research.t2i.t2i_gain_analysis import data
    from research.t2i.t2i_isolate_analysis import checked

    a = root / "analysis"
    meta = audited(a)
    for k, h in meta["scores"].items():
        require(checked(root / k) == h, "Stale overlay")
    require(
        digest(old / "report/loss.csv") == read(old / "report/score.json")["files"]["loss.csv"],
        "Changed original",
    )
    base = curves_for(old)
    blocks = by_group(data(a / "blocks.csv"), ["seed", "group", "span"])
    info = {}
    slides = []
    for span in SPANS:
        source = root / str(span)
        curves = curves_for(source)
        selections = by_group(data(source / "report/selected.csv"), ["seed", "group", "arm"])
        for tag, seed, job in jobs(source):
            g = job["group"]
            if g not in info:
                info[g] = originals(root, job)
            rank = read(source / f"spectrum/{tag}.json")
            require(
                digest(source / f"spectrum/{tag}.json")
                == read(source / "locked/evidence.json")["geometry"][f"active/{tag}"],
                "Rank mismatch",
            )
            viewblocks = []
            for v in blocks[seed, g, span]:
                b = pick(
                    v,
                    (
                        "step",
                        "left",
                        "source",
                        "cumulative",
                        "batch",
                        "actual",
                        "other",
                        "snr",
                        "snr_batch",
                        "threshold",
                        "rank",
                        "motion",
                        "warning",
                        "sparse_snr",
                        "prior_visits",
                        "novel",
                        "gap_before",
                        "paired_total",
                        "paired_omitted",
                        "paired_omitted_n",
                        "paired_hits",
                        "first_half",
                        "second_half",
                        "after20",
                        "visits20",
                    ),
                )
                b["exposure"] = list(map(int, v["exposure"].split()))
                viewblocks.append(b)
            decisions = {}
            for key, mode in (("active", span), ("original", "original")):
                decisions[key] = {
                    r["method"]: pick(
                        r,
                        (
                            "step",
                            "cost",
                            "excess",
                            "best",
                            "mse",
                            "minimum",
                            "vs_original_500",
                            "matched_step_pct",
                            "alarm",
                        ),
                    )
                    for r in selections[seed, g, mode]
                    if r["method"] in METHODS
                }
                require(set(decisions[key]) == set(METHODS), "Missing rule in viewer")
            slides.append(
                dict(
                    group=g,
                    seed=seed,
                    span=span,
                    tag=tag,
                    blocks=viewblocks,
                    rank=[[p["step"], clean(np.mean(p["rank"]))] for p in rank["rows"]],
                    loss=curves[seed, g],
                    original=base[seed, g],
                    picks=decisions,
                )
            )
    smooth = []
    ema_rows = by_group(data(root / "ema/report/loss.csv"), ["seed", "group", "variant"])
    picks = by_group(data(root / "ema/report/selected.csv"), ["seed", "group", "scope"])
    for tag, s, j in jobs(root):
        g = j["group"]
        item = dict(group=g, seed=s, n=len(j["ids"]))
        for kind in ("raw", "ema"):
            item[kind] = [
                [clean(v["step"]), clean(v["mse"])]
                for v in sorted(ema_rows[s, g, kind], key=lambda q: q["step"])
            ]
        item["scores"] = [
            pick(q, ("method", "variant", "step", "excess", "ref_pct", "joint_pct", "best", "raw_best"))
            for q in picks[s, g, "fine"]
        ]
        expected = {
            (kind, rule)
            for kind in ("raw", "ema")
            for rule in ("250", "300", "500", "80n", "100n", "80n+100")
        }
        keys = [(v["variant"], v["method"]) for v in item["scores"]]
        require(len(keys) == len(expected) and set(keys) == expected, "Missing paired EMA rule in viewer")
        smooth.append(item)
    expert = root / "expert"
    audit = audited(expert)
    require(audit["main"] == 45 and len(slides) == 16 and len(smooth) == 8, "Incomplete study")
    rows = [
        pick(
            x,
            (
                "product",
                "seed",
                "n",
                "phase",
                "best",
                "raw80",
                "raw80_coarse",
                "ema100",
                "ema100_self",
                "ema100_joint",
                "ema_lag",
                "ema80",
                "fixed500",
                "fixed250",
                "common_best",
            ),
        )
        for x in data(expert / "products.csv")
    ]
    return dict(names=METHODS, images=info, iso=slides, smooth=smooth, expert=rows, seeds=list(NEW_SEEDS))


def render(root, old, output):
    d = content(root, old)
    text = json.dumps(d, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__STUDY__") == 1, "Missing study payload")
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(output / "index.html", html.replace("__STUDY__", text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "old", "output"):
        p.add_argument(k, type=Path)
    render(**vars(p.parse_args()))
