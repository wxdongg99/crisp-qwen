"""Audit matched render receipts and publish a self-contained local CFG gallery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from zju_common import atomic_json, atomic_text, data_url
from zju_common import digest as sha
from zju_common import read as load
from zju_common import indexed_images, require, write_csv
from zju_edit_metrics import diagnostics, pixels
from zju_maskbank import normal_owners, validate_rotation
from zju_pairs import fingerprint, mark
from zju_protocol import CLASSES, bank_plan
from zju_run import verified_records


def verify_inputs(root, masks, small, raw):
    data = root / "data"
    records = load(data / "manifest.json")
    masks_seen = set()
    by_pattern = {}
    plan = bank_plan()
    mode = validate_rotation(records, plan["ids_per_pattern"])
    owners = normal_owners(small, raw)
    mask_files = {label: indexed_images(masks / "fabric" / label) for label in CLASSES}
    keys = set()
    for r in records:
        key = r["key"]
        label = r["label"]
        i = r["number"]
        require(
            key == f"{label}_{i:03d}" and key not in keys and 0 <= i < plan["ids_per_pattern"],
            "Invalid or repeated case ID",
        )
        keys.add(key)
        d = data / "pairs" / key
        mask = mask_files[label][i]
        base = small / "fabric/train/good/all" / r["base"]
        require(
            owners[r["base"]] == r.get("base_pattern", label) and r["mask"] == mask.name,
            "Wrong background or mask assignment",
        )
        require(
            sha(base) == r["base_file_sha"] and sha(mask) == r["mask_file_sha"],
            "Source image or mask changed",
        )
        m = np.asarray(Image.open(mask).convert("L")) >= 128
        require(np.array_equal(m, np.asarray(Image.open(d / "mask.png")) > 0), "Mask pixels differ")
        require(
            int(m.sum()) == r["area"] and hashlib.sha256(m.tobytes()).hexdigest() == r["mask_sha"],
            "Incorrect mask area or digest",
        )
        x = Image.open(base).convert("RGB")
        require(
            fingerprint(x) == r["base_sha"] == fingerprint(Image.open(d / "base.png")),
            "Wrong background pixels",
        )
        require(
            fingerprint(mark(x, m)) == r["guide_sha"] == fingerprint(Image.open(d / "guide.png")),
            "Wrong guide pixels",
        )
        masks_seen.add(r["mask_sha"])
        by_pattern.setdefault(label, set()).add(r["mask_sha"])
    require(len(keys) == plan["positives"], "Incomplete case bank")
    return dict(
        mask_files=len(keys),
        base_mode=mode,
        distinct=len(masks_seen),
        by_pattern={k: len(v) for k, v in by_pattern.items()},
    )


def preview_cases(data, entries, master):
    covered = set()
    cases = {}
    for row in entries:
        key = row["key"]
        require(row == master[key] and key not in cases, "Unknown or repeated preview case")
        folder = data / "pairs" / key
        sources = {k: data_url(folder / f"{k}.png") for k in ("base", "guide", "mask")}
        cases[key] = dict(
            key=key,
            label=row["label"],
            number=row["number"],
            base=row["base"],
            basePattern=row.get("base_pattern", row["label"]),
            area=row["area"],
            seed=row["seed"],
            sources=sources,
            metrics={},
        )
        covered.add(row["base"])
    return cases, covered


def verify_lora(d, tag, preview, cases, plan, scales, audit):
    spec = load(d / "launch.json")
    require(
        spec["input_sha"] == sha(preview) and spec["keys"] == list(cases),
        "Wrong preview inputs",
    )
    require(
        spec["steps"] == plan["render_steps"]
        and sorted(spec["scales"]) == scales
        and spec["negative"] == "",
        "Wrong sampler settings",
    )
    weight = Path(spec["adapter"])
    require(
        spec["weight_sha"] == sha(weight / "pytorch_lora_weights.safetensors"),
        "Wrong LoRA checkpoint",
    )
    cfg = load(weight.parent / "config.json")
    require(cfg["optimizer"] == ("Muon" if tag.startswith("muon") else "AdamW"), "Wrong optimizer")
    require(cfg["objective"] == ("lfp" if tag.endswith("lfp") else "global"), "Wrong training objective")
    receipt = load(weight / "validation.json")
    require(
        receipt["step"] == (plan["generator_step"] if tag.endswith("2k") else cfg["steps"]),
        "Unexpected checkpoint step",
    )
    require(receipt["adapter_sha"] == spec["weight_sha"], "Checkpoint digest mismatch")
    if tag in audit["weights"]:
        require(audit["weights"][tag] == spec["weight_sha"], "Weight differs from audited version")
    audit["weights"][tag] = spec["weight_sha"]
    return spec


def add_ldm(root, cases, add):
    seen = set()
    for line in (root / "ldm_control/records.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] != "ldm":
            continue
        require(
            r["checkpoint"] == 20000 and r["seed"] == 42 and r["key"] not in seen,
            "Wrong LDM version, seed or case",
        )
        key = r["key"]
        path = root / "ldm_control/ldm/42" / (key + ".png")
        require(sha(path) == r["sha256"], "LDM image changed")
        add("ldm", 3, key, path)
        seen.add(key)
    require(seen == set(cases), "Incomplete LDM comparison")


def publish_metrics(root, cases, stats, audit, early, more):
    summary = []
    for method in dict.fromkeys(r["method"] for r in stats):
        for s in sorted({r["cfg"] for r in stats if r["method"] == method}):
            rows = [r for r in stats if r["method"] == method and r["cfg"] == s]
            require(len(rows) == len(cases), "Incomplete preview panel")
            summary.append(
                dict(
                    method=method,
                    cfg=s,
                    n=len(rows),
                    **{
                        k: float(np.mean([r[k] for r in rows]))
                        for k in ("inside", "far", "edit_ap", "tint", "pink_fraction")
                    },
                    drift=sum(r["far"] > 10 for r in rows),
                )
            )
    for name, rows in [("measures", stats), ("summary", summary)]:
        write_csv(root / f"{name}.csv", rows)
    payload = dict(
        baseMode=audit["base_mode"],
        cases=list(cases.values()),
        summary=summary,
        more=more,
        early=early,
    )
    template = Path(__file__).with_name("zju_gallery.html").read_text()
    page = template.replace(
        "/*EVIDENCE*/null", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    )
    atomic_text(root / "GALLERY.html", page)
    atomic_json(root / "audit.json", audit)
    print(audit["renders"], "renders checked")


def publish(a):
    plan = bank_plan()
    root = a.root
    audit = verify_inputs(root, a.masks, a.small, a.raw)
    data = root / "data"
    entries = load(data / "preview.json")
    master = {r["key"]: r for r in load(data / "manifest.json")}
    cases, covered = preview_cases(data, entries, master)
    methods = {"adam": [1.0, 1.5, 2.0, 3.0], "muon": [1.0, 1.5, 2.0, 3.0]}
    if not a.cfg_only:
        methods.update({m: [2.0] for m in ("adam_2k", "muon_2k", "adam_lfp", "muon_lfp")})
        methods["ldm"] = [3.0]
    early = not a.cfg_only and a.early_sweep
    if early:
        methods.update({m: [1.0, 1.5, 3.0] for m in ("adam_2k_sweep", "muon_2k_sweep")})
    stats = []

    def add(tag, scale, key, path):
        r = master[key]
        folder = data / "pairs" / key
        m = np.asarray(Image.open(folder / "mask.png")) > 0
        image, alpha = pixels(path)
        base, _ = pixels(folder / "base.png")
        diag = diagnostics(image, alpha, base, m)
        require(np.isfinite(list(diag.values())).all(), "Nonfinite edit statistics")
        stats.append(
            dict(
                method=tag,
                cfg=scale,
                key=key,
                base=r["base"],
                mask=r["mask"],
                path=str(path.relative_to(root)),
                **diag,
            )
        )
        ident = f"{tag}-{scale:g}"
        cases[key]["sources"][ident] = data_url(path)
        cases[key]["metrics"][ident] = dict(
            inside=round(diag["inside"], 2), far=round(diag["far"], 2), ap=round(diag["edit_ap"] * 100, 1)
        )

    audit.update(weights={}, forward_calls={})
    for folder_name, scales in methods.items():
        tag = folder_name.replace("_sweep", "")
        if tag == "ldm":
            add_ldm(root, cases, add)
            continue
        d = root / folder_name
        spec = verify_lora(d, tag, data / "preview.json", cases, plan, scales, audit)
        for record, path in verified_records(d, spec, master):
            scale = record["scale"]
            audit["forward_calls"][str(scale)] = record["calls"]
            add(tag, scale, record["key"], path)
    audit.update(preview_cases=len(cases), normal_bases=len(covered), renders=len(stats))
    publish_metrics(root, cases, stats, audit, early, not a.cfg_only)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "masks", "small", "raw"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--cfg-only", action="store_true")
    p.add_argument(
        "--early-sweep", action="store_true", help="Include the supplementary 2k CFG 1/1.5/3 renders"
    )
    publish(p.parse_args())
