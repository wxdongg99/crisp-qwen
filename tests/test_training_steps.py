"""CPU regression cases for the training steps and their checkpoint boundaries."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from crisp_qwen.evaluation.zju.classifier import restore_history, run_epoch
from crisp_qwen.evaluation.zju.detector import restore_detector, train_epochs


class TrainingSteps(unittest.TestCase):
    def test_classifier_counts_and_resume(self):
        cl = SimpleNamespace(
            plan={"steps_per_epoch": 2, "epochs": 1},
            lr=0.01,
            set_epoch=Mock(return_value=0.01),
            step=Mock(side_effect=[torch.tensor([1.0, 0.0]), torch.tensor([2.0, 1.0])]),
            order=torch.tensor([[[0, 1], [1, 0]]]),
            check_steps=Mock(),
            restore=Mock(),
        )
        row = run_epoch(cl, 0)
        self.assertEqual((row["steps"], row["loss"], row["train_acc"]), (2, 1.5, 0.5))
        cl.check_steps.assert_called_once_with(2)
        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp) / "last.pt"
            state = dict(signature={"seed": 0}, history=[row], steps=2)
            torch.save(state, last)
            self.assertEqual(restore_history(cl, last, state["signature"]), [row])
            cl.restore.assert_called_once()
            torch.save(dict(state, steps=1), last)
            with self.assertRaises(ValueError):
                restore_history(cl, last, state["signature"])

    @patch("torch.cuda.max_memory_allocated", return_value=0)
    @patch("torch.cuda.set_rng_state")
    @patch("torch.cuda.get_rng_state", return_value=torch.zeros(1))
    def test_detector_interruption_preserves_next_step(self, *unused):
        torch.manual_seed(123)
        patch_size = 6
        x = torch.randn(4, 3, patch_size, patch_size)
        y = torch.rand(4, patch_size, patch_size) > 0.5
        order = torch.tensor([[[0, 2], [1, 3]], [[1, 2], [0, 3]]])
        plan = dict(epochs=2, steps=4, updates_per_epoch=2, lr=0.001, lr_milestones=[1], gamma=0.2)
        signature = dict(scale=3, seed=7, full_init="sample")

        def create():
            torch.manual_seed(1)
            return torch.nn.Conv2d(3, 2, 1)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            full = create()
            last, losses, rates = train_epochs(plan, dest, full, signature, (x, y, order), 0)
            self.assertEqual(rates, [0.001, 0.0002])
            last.unlink()
            first = dict(plan, epochs=1, steps=2)
            train_epochs(first, dest, create(), signature, (x, y, order), 0)
            state = torch.load(last, map_location="cpu", weights_only=True)
            resumed = create()
            _, again, _ = train_epochs(plan, dest, resumed, signature, (x, y, order), 0)
            self.assertEqual(again, losses)
            for a, b in zip(resumed.parameters(), full.parameters()):
                self.assertTrue(torch.equal(a, b))
            state["optimizer"]["state"].clear()
            torch.save(state, last)
            opt = torch.optim.Adam(resumed.parameters(), lr=plan["lr"])
            sch = torch.optim.lr_scheduler.MultiStepLR(opt, [1], gamma=0.2)
            with self.assertRaises(ValueError):
                restore_detector(last, signature, plan, resumed, opt, sch)
