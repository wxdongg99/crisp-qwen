"""Signature checks and PNG publication for an image bank."""

from crisp_qwen.core.io import read
import hashlib
import json
import shutil
from PIL import Image
from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import require
from crisp_qwen.core.images import fingerprint
from crisp_qwen.core.records import verified_records
from crisp_qwen.core.geometry import IMAGE_SIZE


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
