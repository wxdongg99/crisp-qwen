"""CPU end-to-end contract using a copy-of-base generator and a known two-epoch predictor."""

from pathlib import Path
import tempfile
import unittest
import importlib.util
from types import SimpleNamespace
import numpy as np
from PIL import Image

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.images import fingerprint
from crisp_qwen.core.io import CONFIGS, atomic_json, read
from crisp_qwen.core.records import ImageRun, image_path
from crisp_qwen.data.adapters.anomalydiffusion import prepare, export
from crisp_qwen.data.spec import profile
from crisp_qwen.evaluation.native.workflow import conditions, pack, report


def check_schema(name, obj):
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return
    Draft202012Validator(read(CONFIGS / "schemas" / (name + ".json"))).validate(obj)


class ProductPipeline(unittest.TestCase):
    def test_copy_base_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "source" / "widget"
            for name, color in [("train/good", "red"), ("test/good", "green")]:
                (d / name).mkdir(parents=True)
                Image.new("RGB", (256, 256), color).save(d / name / "0.png")
            label = "scratch"
            for name in ("test", "ground_truth"):
                (d / name / label).mkdir(parents=True)
            bank = root / "bank" / "widget" / label
            bank.mkdir(parents=True)
            for i in range(6):
                Image.new("RGB", (256, 256), (7 + i, 36, 77)).save(d / f"test/{label}/{i}.png")
                m = Image.new("L", (256, 256))
                m.paste(1, (i, 5, i + 4, 9))
                m.save(d / f"ground_truth/{label}/{i}.png")
                if i < 2:
                    m.save(bank / f"{i}.png")
            spec = profile("visa")
            p = SimpleNamespace(
                category="widget",
                method="copy",
                labels=[label],
                samples=2,
                steps=2,
                scale=3,
                augmentation="crisp-v2",
                projection="area",
                min_mask_area=1,
                render_steps=2,
                spec=spec,
                eval_epochs=2,
                seeds=[7],
                code={},
                mask_policy="strict",
            )
            atomic_json(root / "experiment.json", vars(p))
            units = root / "units"
            prepare(units, spec, p.category, p.labels, d.parent, root / "bank", p.samples)
            unit = units / label
            data = unit / "data"
            source = unit / "train"
            ckpt = source / "adapter/step-00002"
            ckpt.mkdir(parents=True)
            weights = ckpt / "pytorch_lora_weights.safetensors"
            weights.write_bytes(b"stand-in")
            atomic_json(source / "adapter/config.json", dict(unit=read(data / "unit.json")))
            atomic_json(ckpt / "validation.json", dict(adapter_sha=digest(weights)))
            atomic_json(source / "audit-runs.json", dict(steps_per_arm=dict(adapter=2)))
            rows = read(data / "manifest.json")
            launch = dict(
                input_sha=digest(data / "manifest.json"),
                unit_sha=digest(data / "unit.json"),
                keys=[r["key"] for r in rows],
                weight_sha=digest(weights),
                adapter_kind="lora",
                vae={},
                guidance="global",
                steps=2,
                scales=[3],
            )
            ledger = [
                dict(
                    {k: r[k] for k in ("key", "seed", "guide_sha", "mask_sha")},
                    scale=3,
                    calls=[2, 2],
                    setting="cfg-3",
                )
                for r in rows
            ]
            run = ImageRun(unit / "render", launch, False, {image_path(r): r for r in ledger})
            for row in ledger:
                with Image.open(data / "pairs" / row["key"] / "base.png") as im:
                    run.save(im, row)
            run.finish()
            output = root / "sets" / p.method
            export(units, output, "cfg-3")
            self.assertEqual(len(read(output / "manifest.json")), 2)
            check_schema("export-v1", read(output / "manifest.json"))
            for i, row in enumerate(rows):
                with Image.open(output / f"widget/scratch/image/{i:04d}.png") as im:
                    self.assertEqual(fingerprint(im), row["base_sha"])
            signature = conditions(root, p)
            if importlib.util.find_spec("unet_utils") is None:
                return
            pack(root, p)
            parent = root / "eval" / p.method
            folder = parent / "loc/7/copy"
            folder.mkdir(parents=True)
            inputs = parent / "inputs/copy/index.json"
            self.assertEqual(read(inputs)["conditions"], signature)
            np.save(folder / "selected.npy", np.zeros((5, 256, 256), dtype=np.float32))
            (folder / "best.pt").write_bytes(b"stand-in")
            history = [
                dict(
                    epoch=i,
                    metrics={k: v for k in ("auroc_i", "auroc_p", "ap_i", "ap_p", "pro")},
                    selection=4 * v,
                )
                for i, v in [(1, 0.75), (2, 0.5)]
            ]
            ctl = dict(
                method=p.method,
                category=p.category,
                seed=7,
                task="loc",
                epochs=2,
                samples=2,
                classes=p.labels,
                source=digest(inputs),
                conditions=signature,
            )
            atomic_json(
                folder / "result.json",
                dict(
                    run=ctl,
                    history=history,
                    winner=history[0],
                    replay_max=0,
                    model_sha=digest(folder / "best.pt"),
                    output_sha=digest(folder / "selected.npy"),
                ),
            )
            report(root, p)
            row = read(root / "native.json")["rows"][0]
            check_schema("result-v1", row)
            self.assertEqual(
                (row["epochs"]["loc"], row["selected"]["pro"], row["final"]["pro"]), (1, 0.75, 0.5)
            )
