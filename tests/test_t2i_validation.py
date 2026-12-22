"""Guard the holdout split, sampling schedule, live logs and aggregation without model downloads."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.t2i.train_t2i_mask import collect_validation, command, validation_steps
from research.t2i.t2i_monitor import monitored_accelerator
from research.t2i.t2i_validation import summary, validation_ids
from crisp_qwen.core.io import write_csv


def panel():
    rows = []
    groups = {}
    for key, n in (("grid/glue", 6), ("leather/glue", 3)):
        first = len(rows)
        groups[key] = {
            "support": list(range(first, first + n // 3)),
            "evaluation": list(range(first + n // 3, first + n)),
        }
        for j in range(n):
            rows.append(
                dict(group=key, role="support" if j < n // 3 else "evaluation", pixels=str(first + j))
            )
    return dict(dataset=dict(splits=dict(train_divisor=3, validation_limit=3)), rows=rows, groups=groups)


class ValidationTests(unittest.TestCase):
    def test_validation_uses_global_indices_excluding_training_and_remaining_holdout(self):
        meta = panel()
        self.assertEqual(validation_ids(meta), {"grid/glue": [2, 3, 4], "leather/glue": [7, 8]})
        meta["dataset"]["splits"]["validation_limit"] = 1
        self.assertEqual(validation_ids(meta), {"grid/glue": [2], "leather/glue": [7]})
        meta["groups"]["grid/glue"]["evaluation"].reverse()
        with self.assertRaisesRegex(ValueError, "split"):
            validation_ids(meta)
        meta = panel()
        meta["rows"][0]["pixels"] = meta["rows"][-1]["pixels"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            validation_ids(meta)

    def test_schedule_includes_baseline_checkpoints_and_final_once(self):
        self.assertEqual(validation_steps(8, 2, 3), [0, 2, 3, 4, 6, 8])
        self.assertEqual(validation_steps(1, 100, 250), [0, 1])
        self.assertEqual(validation_steps(5, 0, 2), [])
        with self.assertRaises(ValueError):
            validation_steps(5, -1, 2)
        plain = command("m", "folder", "output", 256, 8, 23)
        live = command("m", "folder", "output", 256, 8, 23, job=Path("job.json"), label="grid/glue")
        self.assertEqual(live[3:5], ["job.json", "grid/glue"])
        self.assertEqual(live[5:], plain[3:])

    def test_live_logging_retains_train_metrics_and_flushes_each_validation(self):
        class Base:
            num_processes = 1

            def prepare_model(self, model):
                return model

            def init_trackers(self):
                self.records = []

            def log(self, values, step=None):
                self.records.append((step, values))

        ids = validation_ids(panel())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch(
                "research.t2i.t2i_monitor.validate", return_value={"grid/glue": 0.25, "leather/glue": 0.5}
            ) as probe:
                acc = monitored_accelerator(Base, [0, 2], {}, ids, root)()
                model = object()
                self.assertIs(acc.prepare_model(model), model)
                acc.init_trackers()
                self.assertTrue((root / "validation.csv").is_file())
                acc.log({"loss": 1.0}, step=1)
                acc.log({"loss": 3.0}, step=2)
                self.assertEqual(probe.call_count, 2)
                self.assertEqual(acc.records[1], (1, {"loss": 1.0}))
                self.assertEqual(acc.records[2][1]["loss"], 3.0)
                self.assertEqual(acc.records[2][1]["val_loss"], 0.35)
                self.assertEqual(acc.records[2][1]["validation/grid/glue"], 0.25)
                with (root / "validation.csv").open() as f:
                    first, last = csv.DictReader(f)
                self.assertEqual(first["train_loss"], "")
                self.assertEqual(float(last["train_loss"]), 2.0)
                self.assertEqual((last["images"], last["draws"]), ("5", "20"))

    def test_independent_aggregation_checks_steps_and_weights_unequal_groups(self):
        ids = validation_ids(panel())
        plan = dict(steps=[0, 2], ids=ids)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs = {k: root / k for k in ids}
            for key, v in zip(runs, [0.25, 0.5]):
                folder = runs[key]
                folder.mkdir(parents=True)
                write_csv(
                    folder / "validation.csv",
                    [dict(step=i, train_loss=i, **summary({key: v}, {key: ids[key]})) for i in [0, 2]],
                )
            collect_validation(root, runs, plan)
            with (root / "validation.csv").open() as f:
                row = list(csv.DictReader(f))[-1]
            self.assertAlmostEqual(float(row["val_loss"]), 0.35)
            self.assertAlmostEqual(float(row["macro_val_loss"]), 0.375)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                collect_validation(root, runs, dict(plan, steps=[0, 1, 2]))
