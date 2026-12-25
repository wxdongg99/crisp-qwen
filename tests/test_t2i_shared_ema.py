"""Product routing, shared EMA checkpoint recovery, and explicit raw ablations."""

from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import atomic_json, read, write_csv
from research.t2i.t2i_ema import AdapterEMA, WEIGHTS, STATE, export_ema
from research.t2i.t2i_policy import product_counts, shared_steps, budgets, strategy_for, DEFAULT, DECAY
from research.t2i.t2i_routes import MaskAdapters
from research.t2i.train_t2i_mask import collect_validation, monitoring, worker_command
from tests.test_t2i_validation import panel


def args(**kw):
    settings = dict(
        steps=None,
        independent=None,
        checkpoint_steps=None,
        arm="repeat",
        vae="texture-fix",
        strategy=None,
    )
    return SimpleNamespace(**{**settings, **kw})


class SharedBudgets(unittest.TestCase):
    def test_sealed_six_product_schedule(self):
        self.assertEqual(DEFAULT, "ema50n")
        for n, goal in [
            (1, 100),
            (2, 100),
            (3, 200),
            (17, 900),
            (18, 900),
            (27, 1400),
            (29, 1500),
            (34, 1700),
        ]:
            self.assertEqual(shared_steps(DEFAULT, n), goal)
            self.assertEqual(shared_steps("ema100n", n), 100 * n)
            self.assertEqual(shared_steps("raw500", n), 500)
        self.assertRaises(ValueError, shared_steps, DEFAULT, 0)

    def test_count_distinct_original_support_within_products(self):
        m = panel()
        m["rows"][1]["pixels"] = m["rows"][0]["pixels"]
        m["rows"][6]["pixels"] = m["rows"][0]["pixels"]
        m["per_class"] = 120
        self.assertEqual(product_counts(m), {"grid": 1, "leather": 1})
        self.assertEqual(budgets(m, args(strategy="raw500"), None)[0], {"grid": 500, "leather": 500})
        m["groups"].pop("leather/glue")
        self.assertEqual(budgets(m, args(), None)[0], {None: 100})
        m["groups"]["grid/glue"]["support"].append(2)
        self.assertRaises(ValueError, product_counts, m)

    def test_explicit_mode_conflicts_and_old_plan(self):
        self.assertEqual(strategy_for(args(independent=False)), DEFAULT)
        self.assertIsNone(strategy_for(args(steps=500)))
        self.assertIsNone(strategy_for(args(legacy=True)))
        for k in [
            dict(steps=1, strategy=DEFAULT),
            dict(independent=True, strategy="raw500"),
            dict(legacy=True, strategy=DEFAULT),
        ]:
            self.assertRaises(ValueError, strategy_for, args(**k))

    def test_data_defaults_include_archived_prompts_and_leave_new_defects_generic(self):
        from research.t2i.t2i_policy import data_defaults

        for dataset, label in [("mvtec", "capsule/crack"), ("visa", "chewinggum/scratches")]:
            known = {label: dict(support=[0, 1, 2]), "new/product": dict(support=[3])}
            prompts, count = data_defaults(dict(name=dataset), known)
            self.assertIn(label, prompts)
            self.assertNotIn("new/product", prompts)
            self.assertIsNone(count)

    def test_product_job_and_aggregation(self):
        m = panel()
        m["dataset"]["size"] = 256
        lengths = {"grid": 200, "leather": 100}
        plan, _ = monitoring(m, lengths, 100, 100, 0)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            tag = dict(
                manifest="id",
                arm="repeat",
                seed=7,
                validation=plan,
                options={"panel": name},
                alignment_steps=0,
                steps_by_group=lengths,
                policy={"decay": DECAY},
                checkpoint_steps=100,
            )
            runs = {}
            for product, n in lengths.items():
                folder = root / product
                folder.mkdir()
                runs[product] = folder
                job = folder / "job.json"
                worker_command(job, tag, m, product, root, root, folder, 0)
                self.assertEqual(read(job)["active_groups"], [product + "/glue"])
                self.assertEqual(read(job)["ema_steps"], n)
                write_csv(
                    folder / "validation.csv",
                    [
                        dict(
                            step=i,
                            train_loss=0,
                            val_loss=0.1,
                            **{product + "/glue": 0.25 if product == "grid" else 0.5},
                        )
                        for i in read(job)["steps"]
                    ],
                )
            collect_validation(root, runs, plan)
            import csv

            with (root / "validation.csv").open() as f:
                out = list(csv.DictReader(f))
            self.assertEqual([int(x["step"]) for x in out], [0, 100])
            self.assertAlmostEqual(float(out[-1]["val_loss"]), 0.35)
            write_csv(
                root / "leather/validation.csv",
                [dict(step=i, train_loss=0, val_loss=0.5) for i in [0, 100]],
            )
            self.assertRaisesRegex(ValueError, "Missing per-defect", collect_validation, root, runs, plan)


class AdapterRoutes(unittest.TestCase):
    def test_default_one_per_product_and_explicit_controls(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            panel = p / "inputs/manifest.json"
            panel.parent.mkdir()
            atomic_json(panel, {"groups": {}})
            groups = ["grid/a", "leather/cut", "grid/b"]
            cfg = SimpleNamespace(lora=None, lora_root=None, base=False)
            self.assertRaises(ValueError, MaskAdapters, cfg, panel, groups)
            cfg.base = True
            self.assertIsNone(MaskAdapters(cfg, panel, groups).weight)
            cfg.base = False
            root = p / "lora"
            policy = dict(
                strategy=DEFAULT,
                counts={"grid": 17, "leather": 29},
                scope="product",
                decay=DECAY,
                steps={"grid": 900, "leather": 1500},
            )
            weights = {}
            for c in policy["counts"]:
                (root / c).mkdir(parents=True)
                f = root / c / WEIGHTS
                f.write_text(c)
                weights[c] = digest(f)
            spec = dict(manifest=digest(panel), policy=policy, weights=weights)
            atomic_json(root / "routes.json", spec)
            loader = MaskAdapters(cfg, panel, groups)
            self.assertEqual(loader.weight, weights)

            class Pipe:
                def __init__(self):
                    self.loaded = []

                def load_lora_weights(self, folder, **kw):
                    self.loaded.append(Path(folder).name)

                def get_active_adapters(self):
                    return [self.active]

                def set_adapters(self, a):
                    self.active = a

            pipe = Pipe()
            for g in groups:
                loader.activate(pipe, g)
            self.assertEqual(pipe.loaded, ["grid", "leather"])
            self.assertEqual(pipe.active, "mask_0")
            policy["steps"]["grid"] = 500
            atomic_json(root / "routes.json", spec)
            self.assertRaisesRegex(ValueError, "intermediate", MaskAdapters, cfg, panel, groups)
            spec["policy"].update(strategy="raw500", steps={"grid": 500, "leather": 500}, decay=None)
            atomic_json(root / "routes.json", spec)
            self.assertRaises(ValueError, MaskAdapters, cfg, panel, groups)
            cfg.lora = root
            self.assertEqual(MaskAdapters(cfg, panel, groups).weight, weights)
            (root / "grid" / WEIGHTS).write_text("not the adapter")
            self.assertRaises(ValueError, MaskAdapters, cfg, panel, groups)

    def test_no_implicit_raw_or_partially_trained_weights(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = root / "manifest.json"
            manifest.write_text("demo")
            (root / WEIGHTS).write_bytes(b"bare")
            a = SimpleNamespace(lora=root, lora_root=None)
            self.assertEqual(MaskAdapters(a, manifest, ["grid/cut"]).weight, digest(root / WEIGHTS))
            atomic_json(root / "training.json", {})
            self.assertRaises(ValueError, MaskAdapters, a, manifest, ["grid/cut"])
            atomic_json(
                root / "routes.json", dict(manifest="other", weights={"shared": digest(root / WEIGHTS)})
            )
            self.assertRaises(ValueError, MaskAdapters, a, manifest, ["grid/cut"])


@unittest.skipUnless(all(find_spec(k) for k in ["peft", "torch", "safetensors"]), "Qwen environment")
class RealEMA(unittest.TestCase):
    def test_real_adamw_updates_validation_and_checkpoint_export(self):
        import torch
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from safetensors.torch import save_file, load_file

        def build():
            net = get_peft_model(
                torch.nn.Sequential(torch.nn.Linear(4, 3)),
                LoraConfig(r=2, lora_alpha=2, target_modules=["0"]),
            )
            params = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=0.01)
            ema = AdapterEMA(net, opt)
            return net, opt, ema

        net, opt, a = build()
        old = [x.clone() for x in a.shadow.values]
        for p in a.shadow.live:
            p.grad = torch.ones_like(p)
        opt.step()
        self.assertEqual(a.shadow.step, 1)
        after = [p.clone() for p in a.shadow.live]
        for prev, new, ema in zip(old, after, a.shadow.values):
            torch.testing.assert_close(ema, 0.99 * prev + 0.01 * new)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with a.applied():
                for p, v in zip(a.shadow.live, a.shadow.values):
                    self.assertTrue(torch.equal(p, v))
                raise RuntimeError("injected")
        for live, ref in zip(a.shadow.live, after):
            self.assertTrue(torch.equal(live, ref))
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            a.save(root, 1)
            raw = {"transformer." + k: v.bfloat16() for k, v in get_peft_model_state_dict(net).items()}
            meta = {"format": "pt", "lora_adapter_metadata": '{"transformer.target_modules":["q","k"]}'}
            save_file(raw, str(root / WEIGHTS), metadata=meta)
            _, _, b = build()
            b.restore(root, 1)
            self.assertEqual(b.shadow.step, 1)
            for v, w in zip(a.shadow.values, b.shadow.values):
                self.assertTrue(torch.equal(v, w))
            target = root / "out.safetensors"
            save_file(raw, str(target))
            export_ema(root, 1, target)
            exported = load_file(str(target))
            for k, v in zip(a.names, a.shadow.values):
                self.assertTrue(torch.equal(exported[k], v.bfloat16()))
            self.assertTrue(any(not torch.equal(exported[k], v) for k, v in raw.items()))
            export_ema(root, 1, target, verify=True)
            meta["lora_adapter_metadata"] = '{"transformer.target_modules":["k","q"]}'
            save_file(raw, str(root / WEIGHTS), metadata=meta)
            export_ema(root, 1, root / "second.safetensors")
            self.assertEqual(digest(target), digest(root / "second.safetensors"))
            self.assertRaises(ValueError, export_ema, root, 2, target)
            save_file(raw, str(target))
            self.assertRaises(ValueError, export_ema, root, 1, target, verify=True)
            (root / STATE).unlink()
            self.assertRaises(FileNotFoundError, b.restore, root, 1)
