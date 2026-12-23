"""Contracts for the optional CUDA path. No downloaded weights or network access."""

import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from crisp_qwen.generation.qwen.augment import CRISP, CRISP_V2, LEGACY, fresh_views
from crisp_qwen.generation.qwen.views import augmentation_device
from crisp_qwen.core.geometry import GUIDE_SLOTS, LATENT_CHANNELS, SIZE, TARGET_TOKENS
from tests import require_qwen


class WarpTests(unittest.TestCase):
    def test_device_policy_preserves_legacy_and_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=True), patch(
            "crisp_qwen.generation.qwen.views.find_spec", return_value=True
        ):
            self.assertEqual(augmentation_device(CRISP_V2, "auto"), "cuda")
            self.assertEqual(augmentation_device(CRISP_V2, "cpu"), "cpu")
            for mode in (CRISP, LEGACY):
                self.assertEqual(augmentation_device(mode, "auto"), "cpu")
                with self.assertRaises(ValueError):
                    augmentation_device(mode, "cuda")
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(augmentation_device(CRISP_V2, "auto"), "cpu")
            with self.assertRaises(ValueError):
                augmentation_device(CRISP_V2, "cuda")
        with patch("crisp_qwen.generation.qwen.views.find_spec", return_value=None):
            self.assertEqual(augmentation_device(CRISP_V2, "auto"), "cpu")

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "Requires CUDA and Triton")
    def test_all_angles_color_clipping_edges_and_partial_batch(self):
        import random

        rng = np.random.default_rng(238)
        rgb = rng.integers(0, 256, size=(SIZE, SIZE, 3), dtype=np.uint8)
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[0, 0] = True
        mask[-1, -1] = True
        mask[85:88, :] = True
        tiny = np.zeros_like(mask)
        tiny[231:234, 0] = True
        sources = [(rgb, mask, dict(key="edge")), (255 - rgb, tiny, dict(key="tiny"))]
        steps = {}
        for j in range(1, 10001):
            degree = random.Random(f"crisp-v2/23/{j}/0").randrange(360)
            steps.setdefault(degree, j)
            if len(steps) == 360:
                break
        self.assertEqual(len(steps), 360)
        slots = [(0, 0), (1, 0)] + [(i, v) for v in steps.values() for i in (0, 1)]
        a = fresh_views(sources, slots, 23, CRISP_V2)
        b = fresh_views(sources, iter(slots), 23, CRISP_V2, device="cuda")
        for _ in slots:
            x, m, r = next(a)
            y, n, s = next(b)
            self.assertEqual(r, s)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(m, n)
        self.assertIsNone(next(b, None))


class CacheTests(unittest.TestCase):
    def setUp(self):
        require_qwen()
        from crisp_qwen.generation.qwen.prompt_graph import GuideEncoder

        self.guide = Image.new("RGB", (SIZE, SIZE))
        self.pipe = Mock()
        self.pad = torch.ones((1, GUIDE_SLOTS), dtype=torch.bool)
        self.ref = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
        self.pipe.encode_prompt.return_value = (self.ref, None, self.pad)
        self.encoder = GuideEncoder(self.pipe, "cuda:0", "auto")

    def test_eager_and_unsupported_stack(self):
        with patch("torch.cuda.device", return_value=nullcontext()), patch(
            "crisp_qwen.generation.qwen.prompt_graph.guide_tokens"
        ), patch(
            "crisp_qwen.generation.qwen.prompt_graph.PromptGraph",
            side_effect=ImportError("missing vision helpers"),
        ):
            actual, _ = self.encoder("a", self.guide)
            self.assertTrue(torch.equal(actual, self.ref))
            self.assertEqual(self.encoder.mode, "eager")
            self.encoder.mode = "graph"
            with self.assertRaises(ImportError):
                self.encoder("b", self.guide)

    def test_caption_parity_and_changed_image(self):
        graph = Mock()
        graph.encode.side_effect = [
            (self.ref, self.pad),
            (self.ref + 1, self.pad),
            (self.ref + 2, self.pad),
        ]
        with patch("torch.cuda.device", return_value=nullcontext()), patch(
            "crisp_qwen.generation.qwen.prompt_graph.guide_tokens"
        ), patch("crisp_qwen.generation.qwen.prompt_graph.PromptGraph", return_value=graph):
            self.encoder("a", self.guide)
            actual, _ = self.encoder("a", Image.new("RGB", (SIZE, SIZE), "white"))
            self.assertTrue(torch.equal(actual, self.ref + 1))
            self.assertEqual(self.pipe.encode_prompt.call_count, 1)
            with self.assertRaisesRegex(ValueError, "differs"):
                self.encoder("b", self.guide)
            self.assertEqual(self.pipe.encode_prompt.call_count, 2)

    def test_changed_layout_fails_before_replay(self):
        from crisp_qwen.generation.qwen.prompt_graph import PromptGraph

        graph = object.__new__(PromptGraph)
        graph.grid = torch.tensor([[1, 16, 16]])
        tokens = SimpleNamespace(image_grid_thw=torch.tensor([[1, 8, 32]]))
        with self.assertRaisesRegex(ValueError, "layout changed"):
            graph.encode(tokens)

    def test_flow_inputs_write_directly_without_aliasing_the_bank(self):
        from crisp_qwen.generation.qwen.flow import FEATURES, FlowInputs

        # Use CPU tensors to exercise the exact same storage code without a model.
        src = object.__new__(FlowInputs)
        src.times = src.sigmas = torch.arange(10, dtype=torch.float32)
        src.bank = {k: torch.arange(12).reshape(3, 4) for k in FEATURES}
        src.generator = torch.Generator()
        buffers = [torch.empty_like(src.bank[k][:1]) for k in FEATURES]
        default = src(2, 5, 31)
        a = src(2, 5, 31, buffers=buffers)
        self.assertTrue(all(x is y for x, y in zip(a, buffers)))
        for x, y in zip(default, a):
            self.assertTrue(torch.equal(x, y))
        self.assertEqual(a[4].shape, (1, TARGET_TOKENS, LATENT_CHANNELS))
        a[2] = a[2] + 1
        self.assertTrue(torch.equal(src.bank["prompt"][2], torch.arange(8, 12)))
        b = src(0, 6, 32, buffers=buffers)
        self.assertTrue(torch.equal(b[0], torch.arange(4)[None]))
        self.assertFalse(torch.equal(default[4], b[4]))

    def test_infinite_late_feature_is_not_published(self):
        import tempfile
        from pathlib import Path
        from crisp_qwen.core.tensors import save_features

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "features.safetensors"
            t = torch.zeros(4 * 1024**2 + 1)
            t[-1] = float("inf")
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                save_features(output, {"prompt": t}, {})
            self.assertFalse(output.exists())
