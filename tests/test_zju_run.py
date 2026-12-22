"""Recovery and provenance checks using local temporary images only."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from crisp_qwen.core.io import atomic_json, locked, staged_dir
from crisp_qwen.core.hashing import digest, hash_bytes
from crisp_qwen.core.queue import run_queue
from crisp_qwen.core.images import fingerprint
from crisp_qwen.core.geometry import IMAGE_SIZE
from crisp_qwen.core.records import ImageRun, image_path
from crisp_qwen.data.zju.sets import ldm_records
from crisp_qwen.data.export import render_records


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "render"
        self.row = dict(
            key="pattern16_000", seed=10, scale=3, guide_sha="guide", mask_sha="mask", calls=[2, 2]
        )
        self.rel = image_path(self.row)
        self.identity = dict(model="demo", steps=2)
        self.image = Image.new("RGB", IMAGE_SIZE, "navy")

    def start(self, resume=False):
        return ImageRun(self.root, self.identity, resume, {self.rel: self.row})

    def test_orphan_quarantine_and_torn_append(self):
        run = self.start()
        target = self.root / self.rel
        target.parent.mkdir()
        target.write_bytes(b"interrupted")
        run.ledger.write_bytes(b'{"key":')
        resumed = self.start(True)
        self.assertFalse(resumed.done)
        resumed.save(self.image, self.row)
        resumed.finish()
        self.assertEqual(next(target.parent.glob("*.orphan-*")).read_bytes(), b"interrupted")
        self.assertEqual(next(self.root.glob("*.partial-*")).read_bytes(), b'{"key":')
        self.assertEqual(self.start(True).done, {self.rel})
        target.write_bytes(b"modified")
        with self.assertRaises(ValueError):
            self.start(True)

    def test_record_tampering_and_duplicate_slots(self):
        run = self.start()
        run.save(self.image, self.row)
        line = run.ledger.read_text()
        run.ledger.write_text(line + line)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.start(True)
        run.ledger.write_text(json.dumps(dict(json.loads(line), seed=11)) + "\n")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.start(True)
        self.identity["steps"] = 3
        with self.assertRaises(ValueError):
            self.start(True)

    def test_stage_failure_and_lock_contention(self):
        with self.assertRaises(RuntimeError), staged_dir(self.root) as stage:
            (stage / "file").touch()
            raise RuntimeError("stop")
        self.assertFalse(self.root.exists())
        processed = []
        with locked(self.root / "busy"):
            run_queue([("busy",), ("free",)], 0, self.root, str, processed.append)
        self.assertEqual(processed, ["free"])

    def test_single_seed_is_exact_and_never_falls_through(self):
        processed = []
        jobs = [("a", 0), ("b", 7), ("a", 7), ("b", 42)]

        def selected(seed, worker=None):
            run_queue(
                jobs,
                worker,
                self.root,
                lambda name, s: f"{name}-{s}",
                lambda *job: processed.append(job),
                seed=seed,
            )

        selected(7)
        self.assertEqual(processed, [("b", 7), ("a", 7)])
        with self.assertRaisesRegex(ValueError, "absent"):
            selected(19)
        with self.assertRaisesRegex(ValueError, "worker"):
            selected(7, 0)
        with locked(self.root / "b-42"), self.assertRaises(BlockingIOError):
            selected(42)
        self.assertEqual(len(processed), 2)

    def test_render_import_is_strict_about_complete_inputs_and_route(self):
        data = self.root.parent
        rows = [{**self.row, "base_sha": "a", "label": "pattern16"}]
        manifest = data / "manifest.json"
        atomic_json(manifest, rows)
        spec = dict(
            keys=[self.row["key"]],
            steps=2,
            scales={"cfg-3-1": [3, 1]},
            input_sha=digest(manifest),
            routes={"pattern16": dict(weight_sha="tail")},
        )
        rec = dict(rows[0], cfg="cfg-3-1", pattern="pattern16", weight_sha="tail")
        run = ImageRun(self.root, spec, False, {image_path(rec): rec})
        run.save(self.image, rec)
        run.finish()
        atomic_json(self.root / "parity.json", dict(max_abs=0, targets={"pattern16": 0}))

        def get(items):
            return list(render_records([self.root], items, data, "cfg-3-1"))

        self.assertEqual(len(get(rows)), 1)
        with self.assertRaises(ValueError):
            get(rows + [dict(rows[0], key="pattern16_001")])
        spec["routes"]["pattern16"]["weight_sha"] = "wrong"
        atomic_json(self.root / "launch.json", spec)
        with self.assertRaises(ValueError):
            get(rows)

    def test_ldm_different_base_requires_pixel_proof(self):
        folder = self.root / "fabric/pattern16"
        for part in ("ori", "mask", "image"):
            (folder / part).mkdir(parents=True)
            self.image.save(folder / part / "0.png")
        mask = np.zeros(IMAGE_SIZE, dtype=bool)
        mask[0, 0] = True
        Image.fromarray(mask.astype("uint8") * 255).save(folder / "mask/0.png")
        row = dict(
            label="pattern16", number=0, mask_sha=hash_bytes(mask), base="123.jpg", base_sha="different"
        )
        with self.assertRaises(ValueError):
            list(ldm_records(self.root, [row], None))
        table = self.root / "ori.csv"
        table.write_text(
            "pattern,filename,base_id,base_pattern,sha256\npattern16,0.png,123,pattern16,"
            + digest(folder / "ori/0.png")
            + "\n"
        )
        info, _, _ = next(ldm_records(self.root, [row], table))
        self.assertIsNone(info["seed"])
        self.assertEqual(info["base_sha"], fingerprint(self.image))
