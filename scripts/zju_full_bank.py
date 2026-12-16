"""Partition a ZJU mask bank or verify and assemble its 3/4/5 CFG renders."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from zju_common import digest, read, require
from zju_maskbank import validate_rotation, validate_source
from zju_pairs import CLASSES, fingerprint
from zju_protocol import DEFAULT_BANK, bank_plan


def partition(rows, preview, plan=None):
    """Interleave patterns within a batch and split by whole batches, preserving the pilot order."""
    plan = plan or bank_plan()
    expected = {f"{label}_{i:03}" for label in CLASSES for i in range(plan["ids_per_pattern"])}
    index = {r["key"]: r for r in rows}
    selected = {r["key"] for r in preview}
    require(
        len(rows) == plan["positives"] and index.keys() == expected, "Incomplete per-fabric input bank"
    )
    require(
        len(preview) == len(selected) == len(CLASSES) * plan["preview_per_pattern"]
        and all(index.get(r["key"]) == r for r in preview),
        "Expected the preselected cases from the bank",
    )
    parts = {}
    for name, group in [("probe", preview), ("bank", [r for r in rows if r["key"] not in selected])]:
        by_fabric = [[r for r in group if r["label"] == label] for label in CLASSES]
        require(all(len(f) * len(CLASSES) == len(group) for f in by_fabric), "Unequal fabric counts")
        blocks = list(zip(*by_fabric))
        for i in (0, 1):
            parts[name + str(i)] = [row for block in blocks[i::2] for row in block]
    return parts


def validate_record(row, record, plan=None):
    plan = plan or bank_plan()
    require(
        record["scale"] in plan["scales"] and record["calls"] == [plan["render_steps"]] * 2,
        "Incorrect CFG or branch counts",
    )
    require(
        all(row[k] == record[k] for k in ("key", "guide_sha", "mask_sha", "seed")), "Unpaired generation"
    )


def inspect_bank(root, source, adapter, prepare=False, protocol=DEFAULT_BANK):
    plan = bank_plan(protocol if prepare else root / "protocol.json")
    anchor = plan["scales"][0]
    cfg = read(adapter.parent / "config.json")
    ck = read(adapter / "validation.json")
    require(
        cfg["optimizer"] == "AdamW"
        and cfg["objective"] == "global"
        and ck["step"] == plan["generator_step"],
        adapter,
    )
    weight = digest(adapter / "pytorch_lora_weights.safetensors")
    require(weight == ck["adapter_sha"], adapter)
    # Pin the reference preview to this exact mask/base manifest. This also
    # supports a new pool without requiring an unrelated multi-model gallery.
    if (source / "audit.json").exists():
        recorded = read(source / "audit.json")["weights"].get("adam_2k")
        require(recorded is None or recorded == weight, "Different gallery adapter")
    prior = read(source / "adam_2k_sweep/launch.json")
    require(
        prior["weight_sha"] == weight
        and anchor in prior["scales"]
        and prior["steps"] == plan["render_steps"]
        and prior["negative"] == "",
        "Mismatched Anchor CFG reference",
    )
    data = source / "data"
    rows = read(data / "manifest.json")
    preview = read(data / "preview.json")
    require(
        prior["input_sha"] == digest(data / "preview.json")
        and prior["keys"] == [r["key"] for r in preview],
        "Anchor CFG reference uses different input conditions",
    )
    parts = partition(rows, preview, plan)
    if prepare:
        validate_source(data, rows, plan["ids_per_pattern"])
    info = dict(
        weight=weight,
        data=digest(data / "manifest.json"),
        preview=digest(data / "preview.json"),
        partitions={},
    )
    target = root / "inputs"
    for chunk, group in parts.items():
        d = target / chunk
        manifest = d / "manifest.json"
        if prepare:
            d.mkdir(parents=True, exist_ok=False)
            (d / "pairs").symlink_to((data / "pairs").resolve(), target_is_directory=True)
            manifest.write_text(json.dumps(group, indent=2))
        require(read(manifest) == group and (d / "pairs").samefile(data / "pairs"), manifest)
        info["partitions"][chunk] = dict(n=len(group), sha256=digest(manifest))
    if prepare:
        (target / "manifest.json").write_text(json.dumps(info, indent=2))
        shutil.copyfile(protocol, root / "protocol.json")
    require(info == read(target / "manifest.json"), "Input or adapter fingerprints changed")
    return info, parts, rows


def verify_parts(root, source, adapter, only_probe=False):
    info, parts, rows = inspect_bank(root, source, adapter)
    plan = bank_plan(root / "protocol.json")
    scales = plan["scales"]
    dataset = {s: {} for s in scales}
    for name, group in parts.items():
        if only_probe and name.startswith("bank"):
            continue
        d = root / name
        spec = read(d / "launch.json")
        require(
            spec["weight_sha"] == info["weight"]
            and spec["input_sha"] == info["partitions"][name]["sha256"],
            d,
        )
        require(
            spec["negative"] == "" and spec["steps"] == plan["render_steps"] and spec["scales"] == scales,
            d,
        )
        require(spec["batch"] == plan["render_batch"] and spec["keys"] == [r["key"] for r in group], d)
        require(spec["model"] == read(adapter.parent / "config.json")["model"], d)
        index = {r["key"]: r for r in group}
        need = {(key, s) for key in index for s in scales}
        for line in (d / "records.jsonl").read_text().splitlines():
            rec = json.loads(line)
            key = rec["key"]
            row = index[key]
            validate_record(row, rec, plan)
            s = int(rec["scale"])
            need.remove((key, s))
            f = d / f"cfg-{s}" / (key + ".png")
            require(key not in dataset[s] and digest(f) == rec["sha256"], f)
            if name.startswith("probe") and s == scales[0]:
                require(digest(source / f"adam_2k_sweep/cfg-{s}" / f.name) == rec["sha256"], f)
            dataset[s][key] = (f, rec["sha256"])
        require(not need, f"Incomplete {name}: missing {len(need)} image(s)")
    return dataset, rows


def assemble(root, source, adapter):
    """Create lossless, independent output trees. Keep the original shard receipts intact."""
    dest = root / "sets"
    if dest.exists():
        raise FileExistsError(dest)
    generated, rows = verify_parts(root, source, adapter)
    plan = bank_plan(root / "protocol.json")
    scales = plan["scales"]
    validate_source(source / "data", rows, plan["ids_per_pattern"])
    with tempfile.TemporaryDirectory(dir=root, prefix=".verifying-") as tmp:
        staging = Path(tmp) / "sets"
        index = []
        for row in rows:
            key = row["key"]
            parent = Path("fabric") / row["label"]
            name = str(row["number"]) + ".png"
            paths = source / "data/pairs" / key
            record = dict(row, renders={})
            for s in scales:
                f, expected = generated[s][key]
                d = staging / f"cfg-{s}" / parent
                for part, item in [
                    ("image", f),
                    ("mask", paths / "mask.png"),
                    ("ori", paths / "base.png"),
                ]:
                    out = d / part / name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(item, out)
                    require(digest(out) == (expected if part == "image" else digest(item)), out)
                with Image.open(d / "image" / name) as image:
                    require(image.mode in ("RGB", "RGBA") and image.size == (256, 256), f)
                    image.load()
                    record["renders"][str(s)] = dict(file_sha=expected, rgb_sha=fingerprint(image))
            index.append(record)
        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(index, indent=2))
        summary = dict(
            total=len(rows) * len(scales),
            conditions=len(rows),
            unique_masks=len({r["mask_sha"] for r in rows}),
            bases=len({r["base_sha"] for r in rows}),
            base_mode=validate_rotation(rows, plan["ids_per_pattern"]),
            manifest_sha=digest(manifest),
            protocol_sha=digest(root / "protocol.json"),
            preview_matches=len(CLASSES) * plan["preview_per_pattern"],
            preview_scale=scales[0],
            unique_outputs={s: len({r["renders"][str(s)]["rgb_sha"] for r in index}) for s in scales},
        )
        (staging / "verified.json").write_text(json.dumps(summary, indent=2))
        staging.rename(dest)
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "probe", "assemble"])
    for name in ("root", "source", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_BANK, help="Template for prepare")
    args = parser.parse_args()
    if args.action == "prepare":
        inspect_bank(args.root, args.source, args.adapter, prepare=True, protocol=args.protocol)
    elif args.action == "probe":
        generated, _ = verify_parts(args.root, args.source, args.adapter, only_probe=True)
        print("Checked previews", {s: len(items) for s, items in generated.items()})
    else:
        assemble(args.root, args.source, args.adapter)
