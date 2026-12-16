"""Audit matched render receipts and publish a self-contained local CFG gallery."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from zju_common import data_url
from zju_common import digest as sha
from zju_common import read as load
from zju_edit_metrics import diagnostics, pixels
from zju_maskbank import normal_owners, validate_rotation
from zju_pairs import fingerprint, mark
from zju_protocol import bank_plan


def verify_inputs(root, masks, small, raw):
    data = root / "data"
    records = load(data / "manifest.json")
    masks_seen = set()
    by_pattern = {}
    plan = bank_plan()
    mode = validate_rotation(records, plan["ids_per_pattern"])
    owners = normal_owners(small, raw)
    keys = set()
    for r in records:
        key = r["key"]
        label = r["label"]
        i = r["number"]
        assert key == f"{label}_{i:03d}" and key not in keys and 0 <= i < plan["ids_per_pattern"]
        keys.add(key)
        d = data / "pairs" / key
        mask = masks / "fabric" / label / f"{i}.jpg"
        base = small / "fabric/train/good/all" / r["base"]
        assert owners[r["base"]] == r.get("base_pattern", label) and r["mask"] == mask.name
        assert sha(base) == r["base_file_sha"] and sha(mask) == r["mask_file_sha"]
        m = np.asarray(Image.open(mask).convert("L")) >= 128
        assert np.array_equal(m, np.asarray(Image.open(d / "mask.png")) > 0)
        assert int(m.sum()) == r["area"] and hashlib.sha256(m.tobytes()).hexdigest() == r["mask_sha"]
        x = Image.open(base).convert("RGB")
        assert fingerprint(x) == r["base_sha"] == fingerprint(Image.open(d / "base.png"))
        assert fingerprint(mark(x, m)) == r["guide_sha"] == fingerprint(Image.open(d / "guide.png"))
        masks_seen.add(r["mask_sha"])
        by_pattern.setdefault(label, set()).add(r["mask_sha"])
    assert len(keys) == plan["positives"]
    return dict(
        mask_files=len(keys),
        base_mode=mode,
        distinct=len(masks_seen),
        by_pattern={k: len(v) for k, v in by_pattern.items()},
    )


def publish(a):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    plan = bank_plan()
    root = a.root
    audit = verify_inputs(root, a.masks, a.small, a.raw)
    data = root / "data"
    entries = load(data / "preview.json")
    master = {r["key"]: r for r in load(data / "manifest.json")}
    covered = set()
    cases = {}
    for row in entries:
        key = row["key"]
        assert row == master[key] and key not in cases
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
        assert np.isfinite(list(diag.values())).all()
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
            seen = set()
            for line in (root / "ldm_control/records.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["kind"] != "ldm":
                    continue
                assert r["checkpoint"] == 20000 and r["seed"] == 42 and r["key"] not in seen
                key = r["key"]
                path = root / "ldm_control/ldm/42" / (key + ".png")
                assert sha(path) == r["sha256"]
                add(tag, 3, key, path)
                seen.add(key)
            assert seen == set(cases)
            continue
        d = root / folder_name
        spec = load(d / "launch.json")
        assert spec["input_sha"] == sha(data / "preview.json") and spec["keys"] == list(cases)
        assert (
            spec["steps"] == plan["render_steps"]
            and sorted(spec["scales"]) == scales
            and spec["negative"] == ""
        )
        weight = Path(spec["adapter"])
        assert spec["weight_sha"] == sha(weight / "pytorch_lora_weights.safetensors")
        cfg = load(weight.parent / "config.json")
        assert cfg["optimizer"] == ("Muon" if tag.startswith("muon") else "AdamW")
        assert cfg["objective"] == ("lfp" if tag.endswith("lfp") else "global")
        receipt = load(weight / "validation.json")
        assert receipt["step"] == (plan["generator_step"] if tag.endswith("2k") else cfg["steps"])
        assert receipt["adapter_sha"] == spec["weight_sha"]
        if tag in audit["weights"]:
            assert audit["weights"][tag] == spec["weight_sha"]
        audit["weights"][tag] = spec["weight_sha"]
        remaining = {(key, s) for key in cases for s in scales}
        for line in (d / "records.jsonl").read_text().splitlines():
            r = json.loads(line)
            k = r["key"]
            s = r["scale"]
            remaining.remove((k, s))
            assert r["calls"] == [plan["render_steps"]] * (1 if s == 1 else 2)
            audit["forward_calls"][str(s)] = r["calls"]
            assert all(r[x] == master[k][x] for x in ("mask_sha", "guide_sha", "seed"))
            path = d / f"cfg-{s:g}" / (k + ".png")
            assert sha(path) == r["sha256"]
            add(tag, s, k, path)
        if remaining:
            raise ValueError(f"Missing {len(remaining)} renders for {tag}")
    audit.update(preview_cases=len(cases), normal_bases=len(covered), renders=len(stats))
    summary = []
    for method in dict.fromkeys(r["method"] for r in stats):
        for s in sorted({r["cfg"] for r in stats if r["method"] == method}):
            rows = [r for r in stats if r["method"] == method and r["cfg"] == s]
            assert len(rows) == len(entries)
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
        with (root / f"{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    payload = dict(
        baseMode=audit["base_mode"],
        cases=list(cases.values()),
        summary=summary,
        more=not a.cfg_only,
        early=early,
    )
    template = Path(__file__).with_name("zju_gallery.html").read_text()
    page = template.replace(
        "/*EVIDENCE*/null", json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    )
    tmp = root / "gallery.partial"
    tmp.write_text(page)
    tmp.replace(root / "GALLERY.html")
    (root / "audit.json").write_text(json.dumps(audit, indent=2))
    print(audit["renders"], "renders checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "masks", "small", "raw"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--cfg-only", action="store_true")
    p.add_argument(
        "--early-sweep", action="store_true", help="Include the supplementary 2k CFG 1/1.5/3 renders"
    )
    publish(p.parse_args())
