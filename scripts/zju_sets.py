"""Import one complete Qwen or LDM image/mask/base cohort for both downstream tasks."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from zju_common import atomic_json, digest, hash_bytes, read, require, staged_dir
from zju_maskbank import validate_rotation, validate_source
from zju_pairs import fingerprint
from zju_protocol import CLASSES, DEFAULT_BANK, HOLDOUT, IMAGE_SIZE, bank_plan, classifier_run
from zju_run import render_kind, verified_records


def setting_name(setting):
    return setting if isinstance(setting, str) else f"cfg-{setting}"


class GeneratedSet:
    """Common read contract for a named set and historical multi-CFG manifests."""

    def __init__(self, path):
        self.path = Path(path)
        self.manifest = self.path / "manifest.json"
        self.meta = read(self.path / "verified.json")
        self.sha = digest(self.manifest)
        require(self.sha == self.meta["manifest_sha"], "Changed image index")
        self.rows = read(self.manifest)
        self.per = len(self.rows) // len(CLASSES)
        self.mode = validate_rotation(self.rows, self.per)
        expected = [f"{c}_{i:03}" for c in CLASSES for i in range(self.per)]
        require([r["key"] for r in self.rows] == expected, "Invalid ordering or coverage")
        keys = set(self.rows[0]["renders"])
        require(keys and all(set(r["renders"]) == keys for r in self.rows), "Incomplete settings")
        require(
            self.meta["conditions"] == len(expected) and self.meta["total"] == len(expected) * len(keys),
            "Wrong generated-set cardinality",
        )
        self.name = self.meta.get("name")
        if self.name is not None:
            require(
                self.meta["version"] == 1 and keys == {self.name} and valid_name(self.name),
                "Incompatible generated set",
            )

    @classmethod
    def for_run(cls, root, plan):
        data = cls(plan.get("set_dir", root / "sets"))
        if data.name is None:
            require(data.meta["protocol_sha"] == digest(root / "protocol.json"), "Changed protocol")
        else:
            require(
                plan["set_manifest_sha"] == data.sha and plan["scales"] == [data.name],
                "Different source set",
            )
        require(len(data.rows) == plan["positives"], "Wrong positive count")
        return data


def fabric(path, row, setting):
    parent = path if "source" in row else path / f"cfg-{setting}"
    return parent / "fabric" / row["label"]


def valid_name(name):
    return bool(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*", name)) and name not in {
        "base",
        "test",
        "test_rows",
    }


def classifier_cohort(folder, data):
    """Only read frozen inputs. Classification and localization can train in parallel."""
    plan = classifier_run(folder)
    info = read(folder / "inputs/manifest.json")
    rows = folder / "inputs/test_rows.json"
    require(
        plan.get("set_manifest_sha") == info["bank_sha"] == data.sha
        and plan.get("set_name") == data.name
        and data.name in plan["methods"]
        and digest(rows) == info["files"]["test_rows.json"],
        "Different classifier inputs",
    )
    by_split = {}
    entries = read(rows)
    for split in ("holdout", "normal"):
        pixels = sorted(r["sha"] for r in entries if r["split"] == split)
        require(len(pixels) == len(set(pixels)) == HOLDOUT, f"Invalid classifier {split} cohort")
        by_split[split] = pixels
    return dict(seeds=plan["seeds"], classifier_test=by_split)


def bind_detector(root, path, template=DEFAULT_BANK, classifier=None):
    """Pin an external immutable set to a fresh evaluation, leaving its pixels in place."""
    data = GeneratedSet(path)
    require(data.name, "Expected a named set")
    root.mkdir(parents=True, exist_ok=True)
    cohort = classifier_cohort(classifier, data) if classifier else {}
    file = root / "protocol.json"
    if file.exists():
        prior = read(file)
        require(
            all(prior.get(k) == v for k, v in cohort.items()), "Cannot change the frozen detector cohort"
        )
        require(
            prior.get("set_manifest_sha") == data.sha and Path(prior["set_dir"]).samefile(path),
            "Output directory already bound to a different source",
        )
    else:
        raw = read(template)
        raw.update(cohort)
        raw.update(
            set_dir=str(path.resolve()),
            set_manifest_sha=data.sha,
            scales=[data.name],
            ids_per_pattern=data.per,
            generator=data.meta["source"],
        )
        atomic_json(file, raw)
    return GeneratedSet.for_run(root, bank_plan(file))


def image_file(directory, index):
    matches = [p for p in directory.glob(f"{index}.*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    require(len(matches) == 1, f"Missing or ambiguous image {directory}/{index}")
    return matches[0]


def ldm_records(root, rows, ori_index):
    refs = {}
    if ori_index:
        with ori_index.open() as f:
            for rec in csv.DictReader(f):
                key = (rec["pattern"], rec["filename"])
                require(key not in refs, f"Duplicate ori mapping {key}")
                refs[key] = rec
    for row in rows:
        label, n = row["label"], row["number"]
        d = root / "fabric" / label
        image, mask, base = (image_file(d / part, n) for part in ("image", "mask", "ori"))
        with Image.open(mask) as im:
            raw = np.asarray(im.convert("L"))
            require(
                im.size == IMAGE_SIZE
                and hash_bytes(raw >= (128 if raw.max() > 1 else 1)) == row["mask_sha"],
                mask,
            )
        with Image.open(base) as im:
            base_sha = fingerprint(im)
        if ori_index:
            ref = refs.pop((label, base.name))
            require(
                ref["sha256"] == digest(base)
                and ref["base_id"] == Path(row["base"]).stem
                and ref["base_pattern"] == row.get("base_pattern", label),
                base,
            )
        else:
            require(
                base_sha == row["base_sha"],
                f"Different ori pixels, supply a verified --ori-index: {base}",
            )
        item = dict(row, base_sha=base_sha, base_file_sha=digest(base), seed=None)
        item.pop("guide_sha", None)
        yield item, image, base
    require(not refs, "Unmatched ori rows")


def render_records(runs, rows, data, setting):
    by_key = {r["key"]: r for r in rows}
    paths, signature = {}, None
    for run in runs:
        spec = read(run / "launch.json")
        common = {k: v for k, v in spec.items() if k not in ("keys", "shard", "input_sha")}
        require(signature is None or common == signature, "Mixed adapters or sampling settings")
        signature = common
        keys = spec["keys"]
        group = [by_key[k] for k in keys]
        require(len(set(keys)) == len(keys), "Repeated launch key")
        # A shard can be sliced from the master manifest or have its own partition file.
        require(
            spec["input_sha"]
            in (
                digest(data / "manifest.json"),
                hashlib.sha256(json.dumps(group, indent=2).encode()).hexdigest(),
            ),
            "Unrelated input manifest",
        )
        for rec, path in verified_records(run, spec, by_key):
            if path.parent.name == setting:
                require(rec["key"] not in paths, "Same image in multiple shards")
                paths[rec["key"]] = path
    require(paths.keys() == by_key.keys(), "Full evaluation cannot use a partial preview")
    for row in rows:
        yield row, paths[row["key"]], data / "pairs" / row["key"] / "base.png"


def publish_image(src, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        require(im.size == IMAGE_SIZE and im.mode in ("RGB", "RGBA"), src)
        rgb_sha = fingerprint(im)
        if im.format == "PNG":
            shutil.copyfile(src, out)
            require(digest(out) == digest(src), out)
        else:
            im.save(out, format="PNG")
            with Image.open(out) as copied:
                require(fingerprint(copied) == rgb_sha, out)
    return dict(file_sha=digest(out), rgb_sha=rgb_sha)


def build(
    data,
    dest,
    render=None,
    setting=None,
    ldm=None,
    ori_index=None,
    protocol=DEFAULT_BANK,
    base_policy="standard",
):
    require(base_policy in ("source", "standard"), "Invalid negative policy")
    name = dest.name
    require(valid_name(name), "Use a short, safe set directory name")
    plan = bank_plan(protocol)
    rows = read(data / "manifest.json")
    validate_source(data, rows, plan["ids_per_pattern"])
    require(bool(ldm) != bool(render), "Choose exactly one source")
    if ldm:
        source = dict(kind="ldm", run=str(ldm), ori_index_sha=digest(ori_index) if ori_index else None)
        items = ldm_records(ldm, rows, ori_index)
    else:
        require(setting and ori_index is None, "Provide a guidance directory such as cfg-3-1")
        spec = read(render[0] / "launch.json")
        source = dict(
            kind=render_kind(spec)[0],
            guidance=render_kind(spec)[1],
            vae=spec.get("vae", {"kind": "original"}),
            setting=setting,
            runs=[
                dict(
                    path=str(d),
                    launch_sha=digest(d / "launch.json"),
                    ledger_sha=digest(d / "records.jsonl"),
                )
                for d in render
            ],
        )
        items = render_records(render, rows, data, setting)
    source["base_policy"] = base_policy
    with staged_dir(dest) as stage:
        index = []
        differences = 0
        for row, image, base in items:
            original = rows[len(index)]
            require(original["key"] == row["key"], "Source order changed")
            differences += int(row["base_sha"] != original["base_sha"])
            if base_policy == "standard":
                base = data / "pairs" / row["key"] / "base.png"
                row = dict(
                    row,
                    source_base_sha=row["base_sha"],
                    source_base_file_sha=row["base_file_sha"],
                    base_sha=original["base_sha"],
                    base_file_sha=original["base_file_sha"],
                )
            d = stage / "fabric" / row["label"]
            filename = str(row["number"]) + ".png"
            entry = publish_image(image, d / "image" / filename)
            require(publish_image(base, d / "ori" / filename)["rgb_sha"] == row["base_sha"], base)
            mask = data / "pairs" / row["key"] / "mask.png"
            (d / "mask").mkdir(exist_ok=True)
            shutil.copyfile(mask, d / "mask" / filename)
            index.append(dict(row, renders={name: entry}, source=name))
        manifest = stage / "manifest.json"
        atomic_json(manifest, index)
        stats = dict(
            version=1,
            name=name,
            source=source,
            total=len(index),
            conditions=len(index),
            manifest_sha=digest(manifest),
            input_sha=digest(data / "manifest.json"),
            source_base_differences=differences,
            base_pixel_differences=sum(a["base_sha"] != b["base_sha"] for a, b in zip(index, rows)),
        )
        atomic_json(stage / "verified.json", stats)
        GeneratedSet(stage)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_BANK)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--render", type=Path, nargs="+")
    src.add_argument("--ldm", type=Path)
    parser.add_argument("--setting")
    parser.add_argument("--ori-index", type=Path)
    parser.add_argument(
        "--base-policy",
        choices=("source", "standard"),
        default="standard",
        help="Verify source originals and use canonical negatives by default",
    )
    build(**vars(parser.parse_args()))
