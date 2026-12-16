"""Identify the fabric of previously rendered CRISP inputs by exact JPEG hash."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from zju_pairs import CLASSES


def audit(small, raw, generated, output):
    owners = {}
    for label in CLASSES:
        ids = json.loads((raw / f"ImageSets/Patterns/{label}.json").read_text())["normal"]["train"]
        for num in ids:
            if num in owners:
                raise ValueError(f"Ambiguous normal {num}")
            owners[num] = label
    hashes = {}
    for path in (small / "fabric/train/good/all").glob("*.jpg"):
        buf = io.BytesIO()
        with Image.open(path) as im:
            im.convert("RGB").save(buf, format="JPEG")
        key = hashlib.sha256(buf.getvalue()).hexdigest()
        if key in hashes:
            raise ValueError(f"Duplicate JPEG payload for {path}")
        hashes[key] = (owners[path.stem], path.stem)
    rows = []
    for label in CLASSES:
        originals = sorted(
            (generated / "fabric" / label / "ori").glob("*.jpg"), key=lambda p: int(p.stem)
        )
        if not originals:
            raise ValueError(f"Missing originals for {label}")
        for p in originals:
            fingerprint = hashlib.sha256(p.read_bytes()).hexdigest()
            if fingerprint not in hashes:
                raise ValueError(f"No exact JPEG match for {p}")
            source, num = hashes[fingerprint]
            rows.append(
                dict(
                    pattern=label,
                    filename=p.name,
                    base_id=num,
                    base_pattern=source,
                    matched=source == label,
                    sha256=fingerprint,
                )
            )
    print(Counter((r["pattern"], r["base_pattern"]) for r in rows))
    print("matched", sum(r["matched"] for r in rows), "of", len(rows))
    with output.open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("small", "raw", "generated", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    audit(**vars(p.parse_args()))
