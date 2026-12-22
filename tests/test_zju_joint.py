"""Paired LoRA/token storage, sparse Adam clocks and live condition gradients."""

from tests import require_qwen

require_qwen()

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import load_file

from tests.test_zju_adapters import tiny
from crisp_qwen.generation.adapters.registry import LoRA, restore_weights
from crisp_qwen.generation.adapters.embedding import TokenLoRA
from crisp_qwen.core.io import atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.flow import configure_lora, FlowStep
from crisp_qwen.generation.adapters.joint import PREFIX, TOKENS, check_steps
from crisp_qwen.generation.qwen.prompt_graph import capture_word
from crisp_qwen.data.zju.cohort_ids import CLASSES
from crisp_qwen.generation.adapters.tokens import FabricTokens


class JointTests(unittest.TestCase):
    def test_captured_input_is_staging_storage(self):
        bank = torch.nn.Parameter(torch.arange(4.0))

        def fake(fn, example, **kwargs):
            (buffer,) = example
            with torch.no_grad():
                buffer.copy_(torch.zeros_like(buffer))
            return fn

        with patch("torch.cuda.make_graphed_callables", side_effect=fake):
            capture_word(lambda x: x.square(), bank)
        torch.testing.assert_close(bank, torch.arange(4.0))

    def test_tokens_do_not_move_on_another_fabric(self):
        names = [PREFIX + k for k in CLASSES]
        params = {"lora": torch.nn.Parameter(torch.ones(3))}
        params.update({k: torch.nn.Parameter(torch.ones(4)) for k in names})
        opt = torch.optim.AdamW(list(params.values()), lr=0.01, weight_decay=0.1)
        history = []
        for i in [0, 1, 0, 3, 2]:
            previous = {k: p.detach().clone() for k, p in params.items()}
            opt.zero_grad(set_to_none=True)
            (params["lora"].sum() * params[names[i]].sum()).backward()
            opt.step()
            for label in names:
                self.assertEqual(torch.equal(previous[label], params[label]), label != names[i])
            history.append(dict(key=CLASSES[i] + "_001"))
            state = dict(optimizer=opt.state_dict(), trainable=params, step=len(history))
            check_steps(state, history)
        state["optimizer"]["state"][1]["step"].add_(1)
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            check_steps(state, history)

    def test_static_dit_gradient_reaches_the_active_vector(self):
        flow = object.__new__(FlowStep)
        flow.model = torch.nn.Linear(1, 1, bias=False)
        flow.fixed = [torch.zeros(2) for _ in range(3)]
        flow.fixed[2].requires_grad_(True)
        flow.compute = lambda batch, reference: batch[2].square().mean().view(1)
        flow.graph = None
        for k in (1.0, 3.0):
            p = torch.nn.Parameter(torch.tensor([k, 2 * k]))
            flow([flow.fixed[0], flow.fixed[1], p * 2])
            torch.testing.assert_close(p.grad, 4 * p.detach())
        with self.assertRaisesRegex(ValueError, "Missing text gradient"):
            flow([flow.fixed[0], flow.fixed[1], torch.ones(2)])

    def test_positive_token_only_and_bad_prompt(self):
        pipe = MagicMock()
        table = torch.nn.Embedding(6, 3)
        pipe.text_encoder.get_input_embeddings.return_value = table
        pipe.processor.tokenizer.encode.return_value = [2]
        tokens = FabricTokens(pipe)
        self.addCleanup(tokens.handle.remove)
        ids = torch.tensor([[0, 2, 1]])
        baseline = table(ids).detach().clone()
        with torch.no_grad():
            tokens.bank[CLASSES[0]].fill_(45)
        tokens.label = CLASSES[0]
        torch.testing.assert_close(table(ids)[0, 1], torch.full((3,), 45.0))
        tokens.label = CLASSES[1]
        torch.testing.assert_close(table(ids), baseline)
        with self.assertRaisesRegex(ValueError, "one 'pattern'"):
            table(torch.tensor([[2, 2]]))
        tokens.label = None
        torch.testing.assert_close(table(ids), baseline)

    def test_joint_snapshot_and_swapped_token_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            net, params = configure_lora(tiny())
            with torch.no_grad():
                for p in params.values():
                    p.fill_(0.125)
            for i, label in enumerate(CLASSES):
                params[PREFIX + label] = torch.nn.Parameter(torch.full((32,), float(i + 1)))
            path = folder / LoRA.filename
            cfg = dict(
                tune="lora_tokens",
                fabric_token_id=2,
                token_dim=32,
                trainable_tensors=len(params),
                lr=1e-4,
            )
            expected = TokenLoRA.save(net, params, path, None, cfg)
            receipt = dict(adapter_sha=digest(path), **TokenLoRA.extra_receipt(folder))
            atomic_json(folder / "validation.json", receipt)
            _, _, signature = TokenLoRA.checkpoint(folder, cfg)
            self.assertEqual(signature["token_sha"], digest(folder / TOKENS))
            with self.assertRaisesRegex(ValueError, "token configuration"):
                LoRA.checkpoint(folder, {})
            state = dict(
                config=cfg, trainable=expected, optimizer=dict(param_groups=[dict(lr=cfg["lr"])])
            )
            TokenLoRA.audit_weights(cfg, state, load_file(str(path)), receipt)
            targets = {k: torch.nn.Parameter(torch.zeros_like(p)) for k, p in params.items()}
            restore_weights(folder, state, targets, receipt)
            self.assertTrue(all(torch.equal(targets[k], p) for k, p in params.items()))
            pipe = MagicMock()
            pipe.text_encoder.get_input_embeddings.return_value = torch.nn.Embedding(10, 32)
            pipe.processor.tokenizer.encode.return_value = [2]
            hook = TokenLoRA.text_hook(pipe, SimpleNamespace(weights=folder, config=cfg))
            hook.handle.remove()
            self.assertTrue(all(torch.equal(hook.bank[k], params[PREFIX + k]) for k in CLASSES))
            with (folder / TOKENS).open("ab") as f:
                f.write(b"different")
            with self.assertRaisesRegex(ValueError, "Token digest"):
                TokenLoRA.checkpoint(folder, cfg)
            with self.assertRaisesRegex(ValueError, "Token digest"):
                restore_weights(folder, state, params, receipt)
