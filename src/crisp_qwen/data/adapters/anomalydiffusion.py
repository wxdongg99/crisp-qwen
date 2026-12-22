"""Build one isolated LoRA cache per defect and an AnomalyDiffusion evaluation tree."""

import hashlib
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from crisp_qwen.data.spec import FOLDERS, component
from crisp_qwen.data.masks.policy import RULE, minimum as check_minimum, select, threshold
from crisp_qwen.core.io import atomic_json, read, require, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.images import fingerprint, mark
from crisp_qwen.core.geometry import IMAGE_SIZE

EXTENSIONS = {".jpg", ".jpeg", ".bmp", ".png", ".webp"}
RESAMPLE = getattr(Image, "Resampling", Image)


def folders(spec):
    """Profiles only list the names that differ from the MVTec layout."""
    return {**FOLDERS, **spec.get("folders", {})}


def images(directory, recursive=False):
    paths = directory.rglob("*") if recursive else directory.iterdir()

    def order(p):
        return (0, int(p.stem), str(p)) if p.stem.isdecimal() else (1, p.stem, str(p))

    result = sorted((p for p in paths if p.is_file() and p.suffix.lower() in EXTENSIONS), key=order)
    require(result, f"No images in {directory}")
    return result


def matched(root, label, suffix, at=FOLDERS):
    """Never pair independently sorted image and mask lists."""
    xs = images(root / at["defects"] / label)
    masks = images(root / at["truth"] / label)
    by_stem = {p.stem: p for p in masks}
    expected = [p.stem + suffix for p in xs]
    require(
        len(set(expected)) == len(xs) == len(by_stem) == len(masks) and set(by_stem) == set(expected),
        f"Missing, duplicate or surplus ground truth in {root.name}/{label}",
    )
    return [(p, by_stem[key]) for p, key in zip(xs, expected)]


def labels_for(spec, root, category, selected):
    at = folders(spec)
    src = root / component(category)
    available = sorted(
        p.name
        for p in (src / at["defects"]).iterdir()
        if p.is_dir() and p != src / at["test_normal"] and not p.name.startswith(".")
    )
    chosen = available if spec["labels"] == "discover" else spec["labels"]
    labels = selected or chosen
    require(
        labels
        and len(set(labels)) == len(labels)
        and set(map(component, labels)) <= set(chosen) & set(available),
        "Unknown or duplicate defect type",
    )
    return labels


def resize(im, policy, *, mask=False):
    kernel = RESAMPLE.NEAREST if mask else RESAMPLE.LANCZOS
    require(policy in ("pad", "stretch"), "Unknown resize policy")
    if policy == "pad":
        return ImageOps.pad(im, IMAGE_SIZE, method=kernel, color=0)
    return im.resize(IMAGE_SIZE, kernel)


def rgb(path, policy):
    with Image.open(path) as im:
        return resize(im.convert("RGB"), policy)


def foreground(values):
    """Match new_crisp normalize_gt_mask_array on single-channel annotations and mask banks."""
    # Prefer a white foreground when present so that JPEG ringing stays background.
    # Low integer class IDs are labels, not intensities.
    high = values >= 127.5
    return high if high.any() else values > 0


def binary(path, *, allow_empty=False):
    with Image.open(path) as im:
        # A palette can map a nonzero class to black. Preserve its class index.
        values = np.asarray(im if im.mode in ("P", "I", "I;16") else im.convert("L"))
    keep = foreground(values)
    if not allow_empty:
        require(keep.any() and not keep.all(), f"Empty or full mask: {path}")
    return Image.fromarray(keep.astype("uint8") * 255)


def split_keys(spec, label, count):
    rule = spec["splits"]
    n = count // rule["train_divisor"]
    require(
        0 < n < count,
        f"{label}: {count} images yield an empty split. Select a supported defect explicitly.",
    )
    end = n + rule["validation_limit"]
    keys = [f"{label}_{i:04d}" for i in range(count)]
    return dict(train=keys[:n], val=keys[n:end], holdout=keys[end:])


def save_targets(unit, pairs, policy, pilot, native):
    """Keep evaluation at native resolution. Only train and diagnostic rows are cached."""
    records = []
    ids = [(k, group) for group in ("train", "val", "holdout") for k in unit[group]]
    label = unit["label"]
    for (key, split), (path, gt) in zip(ids, pairs):
        m = binary(gt)
        with Image.open(path) as im:
            require(im.size == m.size, f"Geometry mismatch: {path}")
            target = resize(im.convert("RGB"), policy)
        region = resize(m, policy, mask=True)
        mask = np.asarray(region) > 0
        require(mask.any() and not mask.all(), f"Lost defect on resize: {path}")
        if split != "holdout":
            folder = pilot / "pairs" / key
            folder.mkdir(parents=True)
            target.save(folder / "target.png")
            region.save(folder / "mask.png")
        # new_crisp recognizes '_mask.png' from the 'mvtec' component of this view.
        # Canonical numeric names also avoid ambiguity for multi-dot source stems.
        stem = f"{len(records):06d}"
        (native / "test" / label / (stem + path.suffix)).symlink_to(path.absolute())
        m.save(native / "ground_truth" / label / (stem + "_mask.png"))
        records.append(
            dict(
                key=key,
                split=split,
                label=label,
                caption=unit["caption"],
                image=path.name,
                gt=gt.name,
                source_sha=digest(path),
                gt_sha=digest(gt),
                rgb_sha256=fingerprint(target),
                mask_sha256=hash_bytes(mask),
                area=int(mask.sum()),
            )
        )
    atomic_json(pilot / "manifest.json", records)
    atomic_json(pilot / "unit.json", unit)
    return records


def mask_folder(root, spec, category):
    names = spec.get(
        "mask_directories",
        ["{category}"] if spec["name"] != "visa" else ["{category}", "visa_{category}"],
    )
    for name in names:
        path = root / component(name.format(category=category))
        if path.is_dir():
            return path
    raise ValueError(f"Missing mask bank for {category} under {root}")


def area_stats(values):
    return dict(
        count=len(values),
        min=int(min(values)),
        median=float(np.median(values)),
        max=int(max(values)),
        p10=float(np.percentile(values, 10)),
        p90=float(np.percentile(values, 90)),
    )


def select_masks(paths, policy, count, mode, min_mask_area=1):
    stream = (
        (p.name, int(np.count_nonzero(resize(binary(p, allow_empty=True), policy, mask=True))), p)
        for p in paths
    )
    return select(stream, count, mode, min_mask_area)


def bank_slots(unit, normal, masks, policy, count, mode, minimum, archive, reference):
    chosen, inventory = select_masks(masks, policy, count, mode, minimum)
    stream = (
        (src, path, rgb(src, policy), resize(binary(path), policy, mask=True), {})
        for i, path in enumerate(chosen)
        for src in [normal[i % len(normal)]]
    )
    return stream, inventory


def replay_slots(unit, normal, masks, policy, count, mode, minimum, archive, reference):
    from crisp_qwen.data.masks.archive import replay

    return replay(archive, reference, unit, normal, masks, count, minimum, binary), dict(
        policy="archive", invalid=[], minimum=minimum
    )


MASK_SOURCES = {"archive": replay_slots, "bank": bank_slots}


def mask_provider(spec, archive):
    source = spec.get("mask_source", "archive" if archive else "bank")
    require(source in MASK_SOURCES, f"Unknown mask source: {source}")
    require(
        (source == "archive") == bool(archive),
        "Archive source and --conditions-from must be used together",
    )
    return MASK_SOURCES[source]


def make_bank(unit, normal, masks, policy, count, data, mode, minimum, archive, reference, provider=None):
    provider = provider or mask_provider({}, archive)
    stream, inventory = provider(unit, normal, masks, policy, count, mode, minimum, archive, reference)
    rows = []
    for i, (src, path, base, region, extra) in enumerate(stream):
        mask = np.asarray(region) > 0
        guide = mark(base, mask)
        key = f"{unit['label']}_{i:04d}"
        folder = data / "pairs" / key
        folder.mkdir(parents=True)
        for name, im in [("base", base), ("mask", region), ("guide", guide)]:
            im.save(folder / (name + ".png"))
        rows.append(
            dict(
                key=key,
                label=unit["label"],
                number=i,
                base=src.name,
                base_mode="matched",
                category=unit["category"],
                mask=path.name,
                seed=unit["seed"] + i,
                area=int(mask.sum()),
                base_file_sha=digest(src),
                mask_file_sha=digest(path),
                base_sha=fingerprint(base),
                mask_sha=hash_bytes(mask),
                guide_sha=fingerprint(guide),
                caption=unit["caption"],
                **extra,
            )
        )
    require(len(rows) == count, "Incomplete mask source")
    atomic_json(data / "unit.json", unit)
    atomic_json(data / "manifest.json", rows)
    if archive:
        inventory.update(
            distinct_files=len({r["mask"] for r in rows}), reused=count - len({r["mask"] for r in rows})
        )
    return dict(
        inventory,
        unique_masks=len({r["mask_sha"] for r in rows}),
        generated_area=area_stats([r["area"] for r in rows]),
    )


def prepare(
    dest,
    spec,
    category,
    labels,
    root,
    masks,
    count,
    mask_policy="strict",
    *,
    min_mask_area=1,
    conditions_from=None,
    label_policy=None,
    skipped=None,
):
    """Publish all units together, rejecting overlaps even across different defect names."""
    require(
        category != "all" and not set(labels) & {"mvtec-input", "cohort.json"}, "Reserved dataset name"
    )
    min_mask_area = check_minimum(min_mask_area)
    require(
        not conditions_from
        or (mask_policy == "strict" and not label_policy and spec["resize"] == "stretch"),
        "Archive replay requires strict, unpadded slots",
    )
    src = root / component(category)
    bank = mask_folder(masks, spec, category)
    inventory = {}
    at = folders(spec)
    good = src / at["normal"]
    if (good / "all").is_dir():
        good = good / "all"
    normal = images(good, recursive=True)
    test_normal = images(src / at["test_normal"])
    policy = spec["resize"]
    use = {fingerprint(rgb(p, policy)) for p in normal}
    unseen = {fingerprint(rgb(p, policy)) for p in test_normal}
    require(count > 0 and set(labels_for(spec, root, category, labels)) == set(labels), "Invalid inputs")
    with staged_dir(dest) as stage:
        native = stage / "mvtec-input" / category
        for group, paths in [("train", normal), ("test", test_normal)]:
            d = native / group / "good"
            d.mkdir(parents=True)
            for i, path in enumerate(paths):
                (d / f"{i:06d}{path.suffix}").symlink_to(path.absolute())
        for label in labels:
            pairs = matched(src, label, spec["mask_suffix"], at)
            unit = dict(
                dataset=spec["name"],
                category=category,
                label=label,
                resize=policy,
                caption=spec["prompt"].format(
                    category=category.replace("_", " "),
                    label=spec.get("label_names", {}).get(label, label.replace("_", " ")),
                ),
                seed=int.from_bytes(
                    (hashlib.sha256(f"{spec['name']}/{category}/{label}".encode()).digest())[:4], "big"
                ),
                **split_keys(spec, label, len(pairs)),
            )
            for group in ("test", "ground_truth"):
                (native / group / label).mkdir(parents=True)
            job = stage / label
            rows = save_targets(unit, pairs, policy, job / "pilot/data", native)
            require(len(set(r["rgb_sha256"] for r in rows)) == len(rows), f"Duplicate targets in {label}")
            for r in rows:
                (use if r["split"] == "train" else unseen).add(r["rgb_sha256"])
            areas = [r["area"] for r in rows if r["split"] == "train"]
            inventory[label] = make_bank(
                unit,
                normal,
                images(bank / label),
                policy,
                count,
                job / "data",
                (label_policy or {}).get(label, mask_policy),
                threshold(min_mask_area, areas),
                conditions_from,
                stage / "reference" / category / label,
                mask_provider(spec, conditions_from),
            )
            inventory[label]["real_area"] = area_stats(areas)
            print(
                category,
                label,
                "train",
                len(unit["train"]),
                "validation",
                len(unit["val"]),
                "generated conditions",
                count,
                flush=True,
            )
        require(use.isdisjoint(unseen), "Training and evaluation images overlap")
        atomic_json(
            stage / "cohort.json",
            dict(
                mask_inventory=inventory,
                area_reference="train",
                area_rule=RULE,
                min_mask_area=min_mask_area,
                skipped=skipped or {},
                mask_folder=str(bank),
                conditions_from=str(conditions_from) if conditions_from else None,
                spec=spec,
                category=category,
                labels=labels,
                count=count,
                normals=len(normal),
                test_normals=len(test_normal),
            ),
        )


def verify_lora(job):
    """Qwen-specific weight provenance. Condition checks remain mandatory in export."""
    data = job / "data"
    train = job / "train"
    receipt = read(train / "audit-runs.json")
    snapshot = train / "adapter" / f"step-{receipt['steps_per_arm']['adapter']:05d}"
    source = job / "render"
    launch = read(source / "launch.json")
    require(
        read(train / "adapter/config.json")["unit"] == read(data / "unit.json")
        and launch["unit_sha"] == digest(data / "unit.json") == digest(job / "pilot/data/unit.json")
        and launch["weight_sha"]
        == read(snapshot / "validation.json")["adapter_sha"]
        == digest(snapshot / "pytorch_lora_weights.safetensors"),
        "Wrong adapter unit",
    )


def export(units, dest, setting, *, verify=verify_lora):
    """Re-use the verified Qwen render ledger. Only image/mask/ori go to the evaluator."""
    from crisp_qwen.data.export import publish_image, render_records

    cohort = read(units / "cohort.json")
    category = cohort["category"]
    index = []
    with staged_dir(dest) as stage:
        for label in cohort["labels"]:
            job = units / label
            data = job / "data"
            rows = read(data / "manifest.json")
            require(
                len(rows) == cohort["count"]
                and all(
                    row["number"] == i and row["key"] == f"{label}_{i:04d}" for i, row in enumerate(rows)
                ),
                "Incomplete or reordered condition bank",
            )
            source = job / "render"
            verify(job)
            out = stage / category / label
            for row, path, base in render_records([source], rows, data, setting):
                folder = base.parent
                mask = folder / "mask.png"
                with Image.open(base) as b, Image.open(mask) as m, Image.open(
                    folder / "guide.png"
                ) as guide:
                    region = np.asarray(m) > 0
                    require(
                        row["label"] == label
                        and row["category"] == category
                        and fingerprint(b) == row["base_sha"]
                        and hash_bytes(region) == row["mask_sha"]
                        and fingerprint(mark(b, region)) == row["guide_sha"] == fingerprint(guide),
                        f"Changed edit source: {folder}",
                    )
                name = f"{row['number']:04d}.png"
                item = publish_image(path, out / "image" / name)
                for kind, p in (("mask", mask), ("ori", base)):
                    (out / kind).mkdir(exist_ok=True)
                    shutil.copyfile(p, out / kind / name)
                index.append(dict(row, render=item))
        atomic_json(stage / "manifest.json", index)
        atomic_json(
            stage / "verified.json",
            dict(cohort, manifest_sha=digest(stage / "manifest.json"), setting=setting, total=len(index)),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "export"])
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    opts = read(args.run / "experiment.json")
    if args.action == "prepare":
        prepare(
            args.run / "units",
            opts["spec"],
            opts["category"],
            opts["labels"],
            Path(opts["root"]),
            Path(opts["masks"]),
            opts["samples"],
            opts["mask_policy"],
            min_mask_area=opts.get("min_mask_area", 1),
            conditions_from=Path(opts["conditions_from"]) if opts.get("conditions_from") else None,
            label_policy=opts.get("label_policy"),
            skipped=opts.get("skipped"),
        )
    else:
        export(args.run / "units", args.run / "sets" / opts["method"], f"cfg-{opts['scale']:g}")
