"""Exercise the real render loop, image ledger and recovery without GPU or downloads."""

from tests import require_qwen

require_qwen()


import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from PIL import Image

from crisp_qwen.generation.adapters.registry import INFERENCE, Inference
from crisp_qwen.generation.qwen.cfg import bank_batches
from crisp_qwen.core.io import atomic_json, read
from crisp_qwen.core.geometry import GUIDE_SLOTS, IMAGE_SIZE
from crisp_qwen.generation.qwen.render import RenderSpec, render
from crisp_qwen.core.records import verified_records
from crisp_qwen.generation.qwen.vae import VAE


class RenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = RenderSpec(
            self.root,
            self.root / "render",
            "tiny",
            VAE(self.root, {"kind": "texture-fix"}),
            "mock",
            "global",
            2,
            negative="",
            guide=lambda data, row: row["key"],
        )
        self.rows = [
            dict(
                key=f"pattern16_{i:03}",
                label="pattern16",
                caption="defect",
                seed=i + 10,
                mask_sha="mask",
                guide_sha="guide",
            )
            for i in range(3)
        ]
        self.keys = {r["key"]: r for r in self.rows}
        self.info = dict(scales=[3], keys=list(self.keys), steps=2)
        self.pipe = MagicMock(_execution_device="cpu")
        self.pipe.encode_prompt.return_value = (torch.zeros(1, 1, 2), None, torch.ones(1, GUIDE_SLOTS))
        self.seeds = []

        def sample(pipe, prompts, seeds, steps, scale):
            self.assertEqual(len(prompts), 2)
            self.assertEqual(len(pipe.guides), len(seeds))
            self.seeds.append(seeds)
            return [Image.new("RGB", IMAGE_SIZE, (s, 0, 0)) for s in seeds]

        for ctx in [
            patch.dict(INFERENCE, mock=Inference),
            patch("crisp_qwen.generation.qwen.render.pipeline", side_effect=self.new_pipe),
            patch("crisp_qwen.generation.qwen.render.global_sample", side_effect=sample),
        ]:
            ctx.start()
            self.addCleanup(ctx.stop)

    def new_pipe(self, *args):
        self.pipe.text_encoder = MagicMock()
        return self.pipe

    def run_render(self, spec):
        render(spec, self.info, bank_batches(self.rows, 2, None, 2, {"cfg-3": 3}, False))

    def test_partial_batch_replays_original_seeds_and_preserves_commits(self):
        self.run_render(self.spec)
        self.assertEqual(self.seeds, [[10, 11], [12]])
        self.assertEqual(self.pipe.encode_prompt.call_count, 6)
        dest = self.spec.dest
        self.assertEqual(read(dest / "run.json")["adapter"], "mock")
        ledger = dest / "records.jsonl"
        records = ledger.read_bytes().splitlines(keepends=True)
        first = dest / "cfg-3/pattern16_000.png"
        stamp = first.stat().st_mtime_ns
        (dest / "result.json").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete render.*result.json"):
            list(verified_records(dest, read(dest / "launch.json"), self.keys))
        ledger.write_bytes(records[0] + records[2])
        self.seeds.clear()
        resumed = replace(self.spec, resume=True)
        self.run_render(resumed)
        self.assertEqual(self.seeds, [[10, 11]])
        self.assertEqual(stamp, first.stat().st_mtime_ns)
        self.assertEqual(len(list(first.parent.glob("*.orphan-*"))), 1)
        self.run_render(resumed)
        self.assertEqual(self.seeds, [[10, 11]])
        self.assertEqual(len(list(verified_records(dest, read(dest / "launch.json"), self.keys))), 3)
        with self.assertRaises(ValueError):
            self.run_render(replace(resumed, vae=VAE(self.root, {"kind": "original"})))
        header = read(dest / "run.json")
        atomic_json(dest / "run.json", dict(header, guidance="regional"))
        with self.assertRaises(ValueError):
            list(verified_records(dest, read(dest / "launch.json"), self.keys))

    def test_guidance_without_coverage_rejected_before_execution(self):
        with self.assertRaises(ValueError):
            self.run_render(replace(self.spec, guidance="regional"))
        self.assertFalse(self.seeds)
