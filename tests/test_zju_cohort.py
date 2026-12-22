"""A miniature four-pattern pool, including an audited JPEG mismatch in the first slot."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from crisp_qwen.data.zju.cohort import check
from crisp_qwen.data.zju.normals import POOL, encode
from crisp_qwen.evaluation.zju.summary import paired, report
from crisp_qwen.core.io import atomic_json, read, write_csv
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.data.zju.bank import generation_seed
from crisp_qwen.core.images import fingerprint, mark
from crisp_qwen.data.zju.pairs import prompt_for
from crisp_qwen.data.zju.cohort_ids import CLASSES, HOLDOUT, NORMAL_POOL, NORMALS_PER_PATTERN
from crisp_qwen.core.io import CONFIGS
from crisp_qwen.data.zju.protocol import DEFAULT_BANK, check_classifier_cohort
from crisp_qwen.core.geometry import IMAGE_SIZE
from crisp_qwen.data.zju.sets import GeneratedSet, bind_detector, build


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


class GeneratedSetTests(unittest.TestCase):
    """Small metadata-only cases. Pixel integrity is covered by the import test above."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "shared"
        self.out = self.root / "localization"
        self.data.mkdir()
        self.rows = [
            dict(
                key=f"{label}_{i:03}",
                base=f"{i}.jpg",
                base_sha=f"rgb{i}",
                label=label,
                number=i,
                base_mode="mixed",
                base_pattern=CLASSES[i // NORMALS_PER_PATTERN],
                renders={"shared": {}},
            )
            for label in CLASSES
            for i in range(NORMAL_POOL)
        ]
        self.write()

    def write(self):
        path = self.data / "manifest.json"
        atomic_json(path, self.rows)
        atomic_json(
            self.data / "verified.json",
            dict(
                name="shared",
                version=1,
                source={"kind": "test"},
                manifest_sha=digest(path),
                conditions=len(self.rows),
                total=len(self.rows),
            ),
        )

    def test_bind_and_reopen_frozen_plan(self):
        dataset = bind_detector(self.out, self.data)
        self.assertEqual(dataset.per, NORMAL_POOL)
        plan = self.out / "protocol.json"
        saved = plan.read_bytes()
        self.assertEqual(read(plan)["scales"], ["shared"])
        self.assertEqual(bind_detector(self.out, self.data).sha, dataset.sha)
        self.assertEqual(plan.read_bytes(), saved)

    def test_pair_detector_to_signed_classifier_inputs(self):
        source = self.root / "classifier"
        inputs = source / "inputs"
        inputs.mkdir(parents=True)
        dataset = GeneratedSet(self.data)
        raw = dict(
            read(CONFIGS / "zju_classification.json"),
            methods=[dataset.name],
            set_name=dataset.name,
            set_manifest_sha=dataset.sha,
            seeds=[19, 42],
        )
        atomic_json(source / "protocol.json", raw)
        rows = [
            dict(sha=f"{split}_{i}", split=split)
            for split in ("holdout", "val", "normal")
            for i in range(HOLDOUT)
        ]
        atomic_json(inputs / "test_rows.json", rows)
        atomic_json(
            inputs / "manifest.json",
            dict(
                bank_sha=dataset.sha,
                files={"test_rows.json": digest(inputs / "test_rows.json")},
                protocol_sha=digest(source / "protocol.json"),
                methods={dataset.name: dict(rows=len(dataset.rows))},
            ),
        )
        bind_detector(self.out, self.data, classifier=source)
        plan = read(self.out / "protocol.json")
        self.assertEqual(plan["seeds"], raw["seeds"])
        hashes = [r["sha"] for r in rows if r["split"] != "val"]
        check_classifier_cohort(plan, hashes)
        hashes[0] = rows[HOLDOUT]["sha"]
        with self.assertRaisesRegex(ValueError, "disagree"):
            check_classifier_cohort(plan, hashes)
        atomic_json(inputs / "test_rows.json", [])
        with self.assertRaisesRegex(ValueError, "classifier inputs"):
            bind_detector(self.out, self.data, classifier=source)

    def test_changed_manifest_requires_a_new_evaluation(self):
        bind_detector(self.out, self.data)
        self.rows[0]["renders"]["shared"]["rgb_sha"] = "changed"
        atomic_json(self.data / "manifest.json", self.rows)
        with self.assertRaisesRegex(ValueError, "Changed image index"):
            GeneratedSet(self.data)
        self.write()
        with self.assertRaisesRegex(ValueError, "already bound"):
            bind_detector(self.out, self.data)

    def test_missing_setting_or_reordered_rows_cannot_be_bound(self):
        self.rows[0]["renders"] = {}
        self.write()
        with self.assertRaisesRegex(ValueError, "Incomplete settings"):
            bind_detector(self.out, self.data)
        self.rows[0]["renders"] = {"shared": {}}
        self.rows.reverse()
        self.write()
        with self.assertRaisesRegex(ValueError, "ordering"):
            bind_detector(self.out, self.data)
        self.assertFalse((self.out / "protocol.json").exists())


class GalleryTests(unittest.TestCase):
    def test_additional_cohort_requires_a_distinct_name(self):
        from analysis.mixed import methods

        self.assertEqual(methods(["pattern_lora=Independent LoRA"])["pattern_lora"], "Independent LoRA")
        for bad in ("ldm=name", "../set=outside", "demo", "demo="):
            with self.assertRaises(ValueError):
                methods([bad])
        self.assertNotIn("pattern_lora", methods([]))
