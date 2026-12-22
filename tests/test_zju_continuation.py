"""Small contracts for partial banks, immutable parents and the loss panels."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from crisp_qwen.core.io import atomic_json
from crisp_qwen.core.hashing import digest
from crisp_qwen.generation.qwen.continuation import check_indices, parent_run, splice
from crisp_qwen.generation.qwen.batches import schedule_sha
from crisp_qwen.data.zju.cohort_ids import CLASSES, TRAIN, VALIDATION
from crisp_qwen.data.spec import SPLITS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
try:
    from loss_curves import train_blocks, validation, paired_table, panel, attach
finally:
    sys.path.pop(0)


class ExtensionTests(unittest.TestCase):
    def test_keep_unfinished_cycle_and_fix_validation(self):
        n = 3 * TRAIN
        total = n + TRAIN
        label = CLASSES[2]
        views = dict(rows=[dict(key=label + "_001") for _ in range(total + VALIDATION)])

        def bank(ids):
            result = {k: ids for k in ("condition", "target", "mask", "prompt")}
            result["img_mask"] = torch.tensor([False, True])
            return result

        keep = bank(torch.cat([torch.arange(TRAIN), torch.arange(n - TRAIN, n + VALIDATION)]))
        extra = bank(torch.arange(n, total))
        splice(extra, keep, n, total)
        self.assertEqual(
            extra["row_ids"].tolist(), [*range(TRAIN), *range(n - TRAIN, total + VALIDATION)]
        )
        self.assertTrue(torch.equal(extra["target"][-VALIDATION:], torch.arange(n, n + VALIDATION)))
        check_indices(extra, views, label, [TRAIN + 1, n - 9, total - 1], 1)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check_indices(extra, views, label, [TRAIN + 1, n - 9, total - 1], 0)
        extra["row_ids"][0] = extra["row_ids"][1]
        with self.assertRaisesRegex(ValueError, "indices"):
            check_indices(extra, views, label, [0], 0)

    def test_changed_prefix_does_not_authorize_an_extension(self):
        label = CLASSES[0]
        streams = ([0, 1], [10, 11], [1, 2])
        views = dict(rows=[dict(key=label + "_001") for _ in range(2 + VALIDATION)])
        origin = dict(pattern=label, steps=1, cache_sha="a", views_sha="b")
        old = dict(
            **origin,
            tune="lora",
            augmentation="crisp-v2",
            smoke=False,
            lr=1e-4,
            schedule_sha=schedule_sha([0], [10], [1], label),
        )
        cfg = dict(old, steps=2, cache_sha="c", views_sha="d", schedule_sha=schedule_sha(*streams, label))
        bank = {
            k: torch.arange(2 + VALIDATION) for k in ("row_ids", "condition", "prompt", "mask", "target")
        }
        with TemporaryDirectory() as d:
            path = Path(d)
            dest = path / "step-00001"
            dest.mkdir()
            atomic_json(path / "config.json", old)
            (path / "latest").write_text(dest.name)
            atomic_json(dest / "validation.json", dict(step=1, history_length=1, state_sha="e"))
            atomic_json(
                path / "result.json",
                dict(snapshot=dest.name, validation_sha=digest(dest / "validation.json")),
            )
            history = dest / "train.jsonl"
            history.write_text(
                json.dumps(dict(step=1, view=0, index=10, source_step=2, key=label + "_001")) + "\n"
            )
            before, receipt = parent_run(path, cfg, views, streams, bank, origin)
            self.assertEqual(before, old)
            self.assertEqual(receipt["history_sha"], digest(history))
            with self.assertRaisesRegex(ValueError, "options"):
                parent_run(path, dict(cfg, lr=5e-6), views, streams, bank, origin)
            with self.assertRaisesRegex(ValueError, "schedule"):
                parent_run(path, cfg, views, ([0, 1], [12, 11], [1, 2]), bank, origin)
            history.write_text(history.read_text().replace('"index": 10', '"index": 11'))
            with self.assertRaisesRegex(ValueError, "history"):
                parent_run(path, cfg, views, streams, bank, origin)


class LossPanelTests(unittest.TestCase):
    def test_wrong_panel_mean_or_split(self):
        stats = {"global": 0.2, "foreground": 0.3, "background": 0.1}
        times = [125, 375, 625, 875]
        records = [
            dict(key=f"{CLASSES[0]}_{i:03}", index=t, **stats) for i in SPLITS["val"] for t in times
        ]
        obj = dict(mean=stats.copy(), records=records)
        self.assertEqual(validation(obj, CLASSES[0], times), stats)
        with self.assertRaisesRegex(ValueError, "average"):
            validation(dict(obj, mean=dict(stats, foreground=0.5)), CLASSES[0], times)
        records[0]["key"] = CLASSES[0] + "_010"
        with self.assertRaisesRegex(ValueError, "split"):
            validation(obj, CLASSES[0], times)

    def test_training_blocks_and_gallery_do_not_mix_steps(self):
        src = [{"step": i, "global": i, "foreground": 0, "background": 0} for i in range(1, 5)]
        block = train_blocks(src, 2)
        self.assertEqual([v["global"] for v in block.values()], [1.5, 3.5])
        with self.assertRaisesRegex(ValueError, "record"):
            train_blocks(src[:-1], 2)
        data = {(p, k): block for p in [80, 100] for k in CLASSES}
        rows = paired_table(data, "training")
        self.assertEqual(len(rows), 2 * 2 * (len(CLASSES) + 1))
        widget = panel(rows)
        page = attach("<main><nav></nav></main>", widget)
        self.assertIn('href="#zju-loss"', page)
        with self.assertRaisesRegex(ValueError, "original"):
            attach(page, widget)
        data[80, CLASSES[-1]] = {}
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            paired_table(data, "training")
