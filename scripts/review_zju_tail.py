"""Verify paired ZJU previews, compute raw edit diagnostics and publish an offline gallery."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from zju_common import data_url
from zju_common import digest as sha
from zju_common import read as load
from zju_edit_metrics import diagnostics, pixels
from zju_maskbank import validate_rotation
from zju_pairs import fingerprint
from zju_protocol import CLASSES
from zju_routes import route_info


def collect(folder, rows, source_sha, steps, reference=False):
    run = load(folder / "launch.json")
    by_key = {r["key"]: r for r in rows}
    if (
        run["input_sha"] != source_sha
        or run["keys"] != list(by_key)
        or run["steps"] != steps
        or run["negative"]
    ):
        raise ValueError(f"Unpaired preview {folder}")
    if reference:
        if (
            run["scales"] != [3]
            or load(Path(run["adapter"]) / "validation.json")["adapter_sha"] != run["weight_sha"]
        ):
            raise ValueError("Changed LoRA reference")
        tags = {"cfg-3": "LoRA 2k · 3/3"}
    else:
        parity = load(folder / "parity.json")
        if parity["max_abs"] != 0:
            raise ValueError("Sampling differs from the reference")
        suffix = f"{run['step'] // 1000}k" if run["step"] % 1000 == 0 else str(run["step"])
        if "routes" in run:
            if set(run["routes"]) != set(CLASSES) or parity["targets"] != dict.fromkeys(CLASSES, 0):
                raise ValueError("Incomplete per-pattern sampling")
            for target, route in run["routes"].items():
                _, expected = route_info(Path(route["checkpoint"]), target)
                if expected != route or expected["step"] != run["step"]:
                    raise ValueError(f"Wrong checkpoint for {target}")
            run_name = f"独立 DiT · 每类 {suffix}"
        else:
            ckpt = Path(run["checkpoint"])
            cfg, expected = route_info(ckpt, None)
            if any(run.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Changed run {folder}")
            run_name = f"DiT {suffix}"
            if "projection_lr" in cfg:
                run_name += " 加强投影"
        tags = {key: f"{run_name} · {fg:g}/{bg:g}" for key, (fg, bg) in run["scales"].items()}
    paths = {label: {} for label in tags.values()}
    for line in (folder / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = r["key"]
        if reference:
            if r["calls"] != [steps, steps] or r["scale"] != 3:
                raise ValueError("Invalid LoRA record")
            cfg = "cfg-3"
        else:
            cfg = r["cfg"]
        if "routes" in run:
            target = by_key[key]["label"]
            if r["pattern"] != target or r["weight_sha"] != run["routes"][target]["weight_sha"]:
                raise ValueError(f"Routed to a different model: {key}")
        path = folder / cfg / (key + ".png")
        dest = paths[tags[cfg]]
        if key in dest or sha(path) != r["sha256"]:
            raise ValueError(f"Duplicate or modified render {path}")
        if any(r[k] != by_key[key][k] for k in ("seed", "mask_sha", "guide_sha")):
            raise ValueError(f"Condition mismatch {key}")
        dest[key] = path
    if not paths or any(p.keys() != by_key.keys() for p in paths.values()):
        raise ValueError(f"Incomplete preview {folder}")
    return paths


def publish(a):
    data = a.mixed / "data"
    bank = load(data / "manifest.json")
    rows = load(data / "preview.json")
    if (
        validate_rotation(bank) != "mixed"
        or not rows
        or len({r["key"] for r in rows}) != len(rows)
        or any(r not in bank for r in rows)
    ):
        raise ValueError("Expected a unique mixed preview subset")
    source = sha(data / "preview.json")
    anchor = a.mixed / "adam_2k_sweep"
    steps = load(anchor / "launch.json")["steps"]
    methods = collect(anchor, rows, source, steps, reference=True)
    for folder in a.renders:
        new = collect(folder, rows, source, steps)
        if new.keys() & methods.keys():
            raise ValueError("Duplicate run label")
        methods.update(new)
    metrics, cases = [], []
    for r in rows:
        key = r["key"]
        path = data / "pairs" / key
        if any(fingerprint(Image.open(path / (k + ".png"))) != r[k + "_sha"] for k in ("guide", "base")):
            raise ValueError(f"Input changed for {key}")
        mask = np.asarray(Image.open(path / "mask.png").convert("L")) > 0
        if hashlib.sha256(mask.tobytes()).hexdigest() != r["mask_sha"]:
            raise ValueError(f"Changed mask for {key}")
        base = pixels(path / "base.png")[0]
        images = {
            tag: data_url(path / filename)
            for tag, filename in [
                ("正常底图", "base.png"),
                ("遮挡条件", "guide.png"),
                ("原始掩膜", "mask.png"),
            ]
        }
        for method, files in methods.items():
            images[method] = data_url(files[key])
            diag = diagnostics(*pixels(files[key]), base, mask)
            if not np.isfinite(list(diag.values())).all():
                raise ValueError(f"Non-finite diagnostics for {key}")
            metrics.append(
                dict(key=key, method=method, fabric=r["label"], base=r["base_pattern"], **diag)
            )
        cases.append(
            dict(
                key=key,
                seed=r["seed"],
                base=r["base"],
                source=r["base_pattern"],
                area=r["area"] / 65536,
                images=images,
            )
        )
    fields = ["inside", "outside", "far", "gain", "edit_ap", "tint", "pink_fraction"]
    summary = {
        m: {k: mean(row[k] for row in metrics if row["method"] == m) for k in fields} for m in methods
    }
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "preview_metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    template = Path(__file__).with_name("zju_tail_gallery.html").read_text()
    payload = json.dumps(dict(cases=cases, summary=summary), ensure_ascii=False).replace("</", "<\\/")
    (a.out / "GALLERY.html").write_text(
        template.replace("__DATA__", payload)
        .replace("__STEPS__", str(steps))
        .replace("__COUNT__", str(len(rows)))
    )
    print("verified", len(metrics), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mixed", type=Path, required=True)
    p.add_argument("--renders", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    publish(p.parse_args())
