"""A miniature four-pattern pool, including an audited JPEG mismatch in the first slot."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from check_zju_cohort import check
from rebuild_zju_normals import POOL, encode
from summarize_zju_mixed import paired, report
from zju_common import atomic_json, digest, hash_bytes, read, write_csv
from zju_maskbank import generation_seed
from zju_pairs import fingerprint, mark, prompt_for
from zju_protocol import CLASSES, DEFAULT_BANK, IMAGE_SIZE, NORMAL_POOL, NORMALS_PER_PATTERN
from zju_sets import GeneratedSet, build


class CohortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_standard_negatives_and_source_proof(self):
        large, small, bank, raw, dest = [self.root / k for k in ("native", "small", "bank", "raw", "ldm")]
        for base in (large, small):
            (base / POOL).mkdir(parents=True)
        rows = []
        refs = []
        mask = np.zeros(IMAGE_SIZE, dtype=bool)
        mask[:5] = True
        for i in range(NORMAL_POOL):
            name = f"{i}.jpg"
            Image.new("L", (512, 512), 10 * i).save(large / POOL / name, quality=95)
            (small / POOL / name).write_bytes(encode(large / POOL / name))
        for label in CLASSES:
            folder = raw / "fabric" / label
            for k in ("ori", "mask", "image"):
                (folder / k).mkdir(parents=True)
            for i in range(NORMAL_POOL):
                key = f"{label}_{i:03}"
                name = f"{i}.jpg"
                owner = CLASSES[i // NORMALS_PER_PATTERN]
                with Image.open(small / POOL / name) as im:
                    rgb = im.convert("RGB")
                base = bank / "pairs" / key
                base.mkdir(parents=True)
                rgb.save(base / "base.png")
                guide = mark(rgb, mask)
                guide.save(base / "guide.png")
                binary = Image.fromarray(mask.astype("uint8") * 255)
                binary.save(base / "mask.png")
                binary.save(folder / "mask" / f"{i}.png")
                guide.save(folder / "image" / f"{i}.png")
                path = folder / "ori" / name
                original = rgb.copy()
                if not rows:
                    original.putpixel((100, 100), (240, 240, 240))
                original.save(path)
                refs.append(
                    dict(
                        pattern=label,
                        filename=name,
                        base_id=str(i),
                        base_pattern=owner,
                        sha256=digest(path),
                    )
                )
                rows.append(
                    dict(
                        key=key,
                        base=name,
                        label=label,
                        number=i,
                        base_mode="mixed",
                        base_pattern=owner,
                        seed=generation_seed(label, i),
                        area=int(mask.sum()),
                        caption=prompt_for(label),
                        mask_sha=hash_bytes(mask),
                        base_sha=fingerprint(rgb),
                        base_file_sha=digest(small / POOL / name),
                        guide_sha=fingerprint(guide),
                    )
                )
        protocol = self.root / "protocol.json"
        atomic_json(protocol, dict(read(DEFAULT_BANK), ids_per_pattern=NORMAL_POOL))
        atomic_json(bank / "manifest.json", rows)
        ref = self.root / "refs.csv"
        write_csv(ref, refs)
        build(bank, dest, ldm=raw, ori_index=ref, protocol=protocol)
        result = GeneratedSet(dest)
        self.assertEqual(result.meta["source_base_differences"], 1)
        self.assertEqual(result.meta["base_pixel_differences"], 0)
        self.assertEqual(result.meta["source"]["base_policy"], "standard")
        with self.assertRaisesRegex(ValueError, "recompressed"):
            check(bank, large, small, dest)
        raw2 = self.root / "aligned"
        for r in rows:
            parent = raw / "fabric" / r["label"] / "ori"
            (parent / r["base"]).unlink()
            (parent / Path(r["base"]).with_suffix(".png")).write_bytes(
                (bank / "pairs" / r["key"] / "base.png").read_bytes()
            )
        build(bank, raw2, ldm=raw, protocol=protocol)
        self.assertEqual(
            check(bank, large, small, raw2)["paired_sha"], check(bank, large, small)["paired_sha"]
        )
        (raw2 / "fabric" / CLASSES[0] / "mask" / "0.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            check(bank, large, small, raw2)

    def test_summary_requires_matching_initialization(self):
        seen = {}
        paired(seen, "loc", 0, ["one"])
        with self.assertRaises(ValueError):
            paired(seen, "loc", 0, ["other"])
        rows = [
            dict(method="arm", accuracy=x, seed=i, correct=i, images=1)
            for i, x in enumerate([0.0, 0.5, 1.0])
        ]
        report(self.root, rows)
        self.assertEqual(read(self.root / "paired_summary.json")["arm"]["accuracy"]["sample_sd"], 0.5)
        with (self.root / "paired_seeds.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 3)
