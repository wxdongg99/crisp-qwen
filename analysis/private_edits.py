"""Paired image ablation. Change only the private adapter, never the prompt, guide or batch."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from crisp_qwen.core.io import atomic_json, read, require, write_csv
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.evaluation.zju.edits import diagnostics, pixels
from analysis.gallery import write_gallery
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.core.records import verified_records

LABELS = {"correct": "共享 + 正确小分支", "off": "只用模型自身的共享部分", "rotate": "共享 + 错配小分支"}


def select(rows, keys, batch, per_class):
    selected = []
    for name in CLASSES:
        groups = [keys[i : i + batch] for i in range(0, len(keys), batch)]
        same = [g for g in groups if len(g) == batch and all(rows[k]["label"] == name for k in g)]
        require(len(same) >= per_class > 0, "Not enough full batches for this fabric")
        selected.extend(rows[k] for g in same[:per_class] for k in g)
    return selected


def controls(folder, data, reference, out, per_class):
    from crisp_qwen.generation.adapters.routed import SharedPrivateLoRA
    from crisp_qwen.generation.qwen.cfg import bank_batches
    from crisp_qwen.generation.qwen.render import RenderSpec, render
    from crisp_qwen.generation.qwen.vae import resolve_vae

    base = read(reference / "launch.json")
    rows = {r["key"]: r for r in read(data / "manifest.json")}
    config, routes, source = SharedPrivateLoRA.checkpoint(folder, read(folder.parent / "config.json"))
    vae = resolve_vae(config["model"], config["vae"]["kind"])
    require(
        vae.identity == base["vae"]
        and base["guidance"] == "global"
        and len(base["scales"]) == 1
        and all(base[k] == v for k, v in source.items()),
        "Use the actual deployed checkpoint",
    )
    selection = select(rows, base["keys"], base["batch"], per_class)
    keys = [r["key"] for r in selection]
    lookup = dict(zip(CLASSES, CLASSES[1:] + CLASSES[:1]))
    out.mkdir(exist_ok=False, parents=True)
    mapping = {}
    for case in ("off", "rotate"):
        selected = None if case == "off" else {k: routes[v] for k, v in lookup.items()}
        spec = RenderSpec(
            data,
            out / case,
            config["model"],
            vae,
            "lora" if selected is None else "lora_routed",
            "global",
            base["steps"],
            weights=folder,
            config=config,
            routes=selected,
            negative=base["negative"],
        )
        info = {
            k: base[k] for k in ["adapter", "weight_sha", "steps", "batch", "model", "negative", "scales"]
        }
        info.update(
            keys=keys,
            input_sha=digest(data / "manifest.json"),
            control=case,
            reference_sha=digest(reference / "launch.json"),
        )
        if selected:
            info.update(routes=selected, private_map=lookup)
        (scale,) = base["scales"]
        render(
            spec,
            info,
            bank_batches(
                selection, base["batch"], selected, base["steps"], {f"cfg-{scale:g}": scale}, False
            ),
        )
        mapping[case] = digest(out / case / "records.jsonl")
    atomic_json(
        out / "selection.json",
        dict(reference=digest(reference / "records.jsonl"), keys=keys, controls=mapping),
    )


def measure(data, reference, out):
    src = {r["key"]: r for r in read(data / "manifest.json")}
    folders = dict(correct=reference, off=out / "off", rotate=out / "rotate")
    spec = read(reference / "launch.json")
    selection = read(out / "selection.json")
    require(digest(reference / "records.jsonl") == selection["reference"], "Changed reference")
    picked = selection["keys"]
    logs = {}
    for name, folder in folders.items():
        launch = read(folder / "launch.json")
        if name != "correct":
            require(
                digest(folder / "records.jsonl") == selection["controls"][name]
                and launch["keys"] == picked
                and launch["reference_sha"] == digest(reference / "launch.json")
                and all(
                    launch[k] == spec[k]
                    for k in ("model", "steps", "batch", "scales", "negative", "vae", "weight_sha")
                ),
                "Changed control identity",
            )
        if name == "rotate":
            for idx, label in enumerate(CLASSES):
                require(
                    launch["routes"][label] == spec["routes"][CLASSES[(idx + 1) % len(CLASSES)]],
                    "Wrong rotation",
                )
        if name == "off":
            require(
                not launch.get("routes") and launch["adapter_kind"] == "lora",
                "Expected shared weights only",
            )
        logs[name] = {r["key"]: p for r, p in verified_records(folder, launch, src)}
    cases = []
    stats = []
    deltas = []
    for k in picked:
        item = src[k]
        pair = data / "pairs" / k
        base, _ = pixels(pair / "base.png")
        mask = np.asarray(Image.open(pair / "mask.png")) > 0
        require(
            hash_bytes(base.astype("uint8")) == item["base_sha"] and hash_bytes(mask) == item["mask_sha"],
            "Changed pixels",
        )
        images = {
            title: str(pair / f)
            for title, f in [("正常底图", "base.png"), ("同一引导图", "guide.png"), ("掩膜", "mask.png")]
        }
        for name, title in LABELS.items():
            im, alpha = pixels(logs[name][k])
            images[title] = str(logs[name][k])
            stats.append(dict(key=k, method=name, **diagnostics(im, alpha, base, mask)))
            if name == "correct":
                correct = im
            else:
                diff = np.abs(im - correct)
                deltas.append(
                    dict(
                        key=k,
                        control=name,
                        mae=float(diff.mean()),
                        inside=float(diff[mask].mean()),
                        outside=float(diff[~mask].mean()),
                    )
                )
        cases.append(
            dict(
                key=k,
                source=item["base_pattern"],
                base=item["base"],
                area=float(mask.mean()),
                seed=item["seed"],
                seedLabel="Qwen 种子",
                images=images,
                flags=[item["label"]],
            )
        )
    summary = {
        title: {
            k: mean(r[k] for r in stats if r["method"] == name)
            for k in ("inside", "outside", "far", "edit_ap", "pink_fraction")
        }
        for name, title in LABELS.items()
    }
    write_csv(out / "edits.csv", stats)
    write_csv(out / "changes.csv", deltas)
    atomic_json(
        out / "summary.json",
        dict(
            means=summary,
            n=len(cases),
            vs_correct={
                mode: {
                    k: mean(r[k] for r in deltas if r["control"] == mode)
                    for k in ("mae", "inside", "outside")
                }
                for mode in ("rotate", "off")
            },
        ),
    )
    write_gallery(
        Path("BRANCH_EFFECT.html"),
        cases,
        summary,
        title="Q95 · 小分支对照",
        hint="原始提示词、底图、掩膜和种子不变。",
        notes="三列都使用同一份共享权重。错配按 pattern16 → 17 → 18 → 19 → 16 循环。控制图不计入正式下游训练。",
        metrics=str(out / "edits.csv"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("render", "measure"))
    for key in ("data", "reference", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--folder", type=Path)
    p.add_argument("--per-class", type=int, default=2, help="Full batches per fabric")
    args = p.parse_args()
    if args.action == "render":
        if not args.folder:
            p.error("Supply --folder")
        controls(args.folder, args.data, args.reference, args.out, args.per_class)
    else:
        measure(args.data, args.reference, args.out)
