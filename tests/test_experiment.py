"""Exercise the operator-facing workflow through real CLI and process boundaries."""

import os
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image
from crisp_qwen.core.io import ROOT, read


class ExperimentCLI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.env = dict(
            os.environ,
            PYTHONPATH=str(ROOT / "src"),
            QWEN_PYTHON=sys.executable,
            CUDA_VISIBLE_DEVICES="",
            CRISP_REPO=str(self.dir / "crisp"),
            CRISP_COMMIT="",  # This fixture supplies a private, non-Git CRISP tree.
        )
        self.run_dir = self.dir / "run"
        self.masks = self.dir / "bank"
        self.source = self.dir / "images"

    def call(self, *args, ok=True):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/experiment.py"),
                "--run",
                str(self.run_dir),
                "--dataset",
                "visa",
                "--root",
                str(self.source),
                "--masks",
                str(self.masks),
                "--samples",
                "2",
                *map(str, args),
            ],
            env=self.env,
            cwd=self.dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=45,
        )
        self.assertEqual(result.returncode == 0, ok, result.stdout)
        return result.stdout

    def make(self, category="part", label="cut", n=6):
        d = self.source / category
        bank = self.masks / category / label
        for f in [
            d / "train/good",
            d / "test/good",
            d / "test" / label,
            d / "ground_truth" / label,
            bank,
        ]:
            f.mkdir(exist_ok=True, parents=True)
        for k, color in (("train", 10), ("test", 240)):
            Image.new("RGB", (256, 256), (color, 0, 0)).save(d / k / "good" / "0.png")
        for i in range(n):
            Image.new("RGB", (256, 256), (50 + i, 1, 2)).save(d / "test" / label / f"{i}.png")
            m = Image.new("L", (256, 256))
            m.paste(255, (6, 6, 10, 10))
            m.save(d / "ground_truth" / label / f"{i}.png")
        for i, w in enumerate([1, 2, 3]):
            m = Image.new("L", (256, 256))
            m.paste(1, (0, 0, w, w))
            m.save(bank / f"{i}.png")
        return bank

    def test_custom_dispatch_bundles_the_only_profile(self):
        self.make()
        spec = dict(read(ROOT / "configs/datasets/visa.json"), name="external")
        path = self.dir / "custom.json"
        path.write_text(json.dumps(spec))
        self.call("--dataset", path, "--categories", "all", "--stages", "data", "--export-workers", "1")
        plan = self.run_dir / "dispatch.json"
        path.unlink()
        worker = self.dir / "worker"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/experiment.py"),
                "--run",
                str(worker),
                "--plan",
                str(plan),
                "--stages",
                "data",
                "--root",
                str(self.source),
                "--masks",
                str(self.masks),
            ],
            cwd=self.dir,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(read(worker / "part/experiment.json")["spec"], spec)

    def test_aliased_folders_and_prompt_are_used_by_discovery_and_preparation(self):
        self.make()
        base = self.source / "part"
        for src, dest in [
            ("test/good", "test/ok"),
            ("train/good", "train/ok"),
            ("test", "inspect"),
            ("ground_truth", "truth"),
        ]:
            (base / src).rename(base / dest)
        spec = dict(
            read(ROOT / "configs/datasets/visa.json"),
            name="custom",
            folders=dict(normal="train/ok", test_normal="inspect/ok", defects="inspect", truth="truth"),
            label_names={"cut": "surface scratch"},
            generator="independent",
            evaluator="native",
            executor="local",
            mask_source="bank",
        )
        path = self.dir / "case.json"
        path.write_text(json.dumps(spec))
        self.call("--dataset", path, "--categories", "all", "--stages", "data")
        from tests.test_product_pipeline import check_schema

        check_schema("experiment-v3", read(self.run_dir / "part/experiment.json"))
        unit = read(self.run_dir / "part/units/cut/data/unit.json")
        self.assertIn("surface scratch", unit["caption"])
        self.assertEqual(read(self.run_dir / "part/experiment.json")["labels"], ["cut"])

    def test_incompatible_profile_fails_before_any_job(self):
        from crisp_qwen.data.spec import profile
        from crisp_qwen.workflow.registry import resolve

        spec = read(ROOT / "configs/datasets/mvtec.json")
        path = self.dir / "bad.json"
        for change in (
            dict(folders={"normal": "../other"}),
            dict(folders={"defect": "defects"}),
            dict(label_names={"a": ""}),
            dict(prompt="{lable}"),
            dict(mask_directories=["../../{category}"]),
            dict(layout="new_layout", resize="paad"),
            dict(generator="routed"),
            dict(evaluator="zju"),
            dict(executor="missing"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(spec, **change)))
                resolve(profile(str(path)))

    def test_mistyped_options_rejected(self):
        import json

        self.assertIn("unrecognized arguments", self.call("--refresh", "--resume", ok=False))
        path = self.dir / "custom.json"
        path.write_text(json.dumps(dict(read(ROOT / "configs/datasets/visa.json"), min_mask_aera=50)))
        self.assertIn(
            "min_mask_aera",
            self.call("--dataset", path, "--category", "part", "--stages", "data", ok=False),
        )

    def test_busy_batch_stops_before_second_category(self):
        self.make("a")
        self.make("b")
        self.call("--categories", "a", "b", "--stages", "data")
        probe = self.dir / "nvidia-smi"
        probe.write_text("#!/bin/sh\necho '0, 50'\n")
        probe.chmod(0o755)
        self.env["PATH"] = str(self.dir) + os.pathsep + self.env["PATH"]
        result = self.call(
            "--categories", "a", "b", "--resume", "--stages", "cache", "--keep-going", ok=False
        )
        self.assertIn("GPU 0 needs", result)
        self.assertFalse((self.run_dir / "batch-failures.json").exists())

    def test_first_prepare_failure_can_change_settings_but_success_cannot(self):
        bank = self.make()
        Image.new("L", (256, 256)).save(bank / "0.png")
        args = ["--category", "part", "--stages", "data"]
        self.call(*args, ok=False)
        self.assertFalse((self.run_dir / "units").exists())
        self.call(*args, "--mask-policy", "valid", "--resume")
        self.assertEqual(read(self.run_dir / "units/cut/data/manifest.json")[0]["mask"], "1.png")
        self.call(*args, "--mask-policy", "cycle", "--resume", ok=False)

    def test_unguided_editor_scale_one(self):
        args = ("--category", "part", "--labels", "cut", "--stages", "render", "--dry-run")
        self.assertIn("render-cut", self.call(*args, "--scale", "1"))
        self.assertIn("Invalid budget or CFG scale", self.call(*args, "--scale", "0.9", ok=False))

    def test_default_one_pixel_and_plan_provenance(self):
        self.make()
        self.call("--category", "part", "--stages", "data")
        self.assertEqual(read(self.run_dir / "units/cut/data/manifest.json")[0]["area"], 1)
        entry = read(self.run_dir / "experiment.json").get("code", {}).get("qwen", {})
        self.assertTrue("dirty" in entry and entry.get("source_sha"))
        if (ROOT / ".git").exists():
            self.assertTrue(entry.get("commit"))
        else:
            self.assertIsNone(entry["commit"])

    def test_prefixed_mask_bank_area_and_class_override(self):
        self.make()
        self.make(label="nick")
        (self.masks / "part").rename(self.masks / "visa_part")
        self.call(
            "--category",
            "part",
            "--min-mask-area",
            "5",
            "--label-policy",
            "cut=cycle",
            "nick=cycle",
            "--stages",
            "data",
        )
        item = read(self.run_dir / "units/cohort.json")["mask_inventory"]["cut"]
        self.assertEqual(item["invalid"], ["0.png", "1.png"])
        self.assertEqual(item["reused"], 1)
        self.assertEqual(item["generated_area"]["median"], 9)
        self.assertEqual(item["real_area"]["median"], 16)

    def test_skip_tiny_class_is_explicit_and_audited(self):
        self.make()
        self.make(label="missing", n=2)
        self.call("--category", "part", "--skip-unsupported", "--stages", "data")
        plan = read(self.run_dir / "experiment.json")
        self.assertEqual(plan["labels"], ["cut"])
        self.assertEqual(read(self.run_dir / "units/cohort.json")["skipped"], {"missing": 2})

    def test_multiple_products_partition_without_repeating_work(self):
        for c in ["aa", "bb", "cc"]:
            self.make(c)
        self.call("--categories", "all", "--worker", "0/2", "--stages", "data")
        self.assertTrue((self.run_dir / "aa/units/cohort.json").is_file())
        self.assertFalse((self.run_dir / "bb").exists())
        self.assertTrue((self.run_dir / "cc/units/cohort.json").is_file())
        self.call("--categories", "all", "--worker", "1/2", "--stages", "data")
        self.assertTrue((self.run_dir / "bb/units/cohort.json").is_file())

    def test_seeded_jobs_in_dry_run(self):
        result = self.call(
            "--category",
            "part",
            "--labels",
            "alpha",
            "beta",
            "--dry-run",
            "--stages",
            "eval",
            "--seeds",
            "17",
            "31",
        )
        for task in ["cls", "loc"]:
            for seed in [17, 31]:
                self.assertIn(f"fit-{task}-{seed}", result)
        self.assertFalse(self.run_dir.exists())

    def test_invalid_report_never_changes_resume_or_refresh_policy(self):
        self.make()
        self.call("--categories", "all", "--stages", "data")
        batch = self.run_dir
        root = batch / "part"
        marker = root / "workflow/report.json"
        original = (root / "experiment.json").read_bytes()
        for invalid in ("{}", "[]", "{", json.dumps(read(root / "workflow/source.json"))):
            marker.write_text(invalid)
            for target in (root, batch):
                for flag in ([], ["--refresh-code"]):
                    with self.subTest(root=target.name, refresh=flag, invalid=invalid[:3]):
                        self.run_dir = target
                        msg = self.call("--resume", "--stages", "data", *flag, ok=False)
                        self.assertIn("report.json", msg)
                        self.assertNotIn("Missing prerequisite", msg)
                        self.assertNotIn("Traceback", msg)
                        self.assertEqual((root / "experiment.json").read_bytes(), original)
                        self.assertEqual(marker.read_text(), invalid)

    def test_report_is_bound_to_current_plan_snapshot_and_exact_outputs(self):
        from crisp_qwen.core.hashing import digest

        self.make()
        self.call("--category", "part", "--stages", "data")
        root = self.run_dir
        marker = root / "workflow/report.json"
        for name in ("REPORT.md", "native.json", "native-seeds.csv"):
            (root / name).write_text("{}")
        msg = self.call("--resume", "--stages", "data", ok=False)
        self.assertIn("report.json", msg)
        files = {name: digest(root / name) for name in ("REPORT.md", "native.json", "native-seeds.csv")}
        report = dict(read(root / "workflow/source.json"), stage="report", files=files)
        for bad in (
            dict(plan_sha="wrong"),
            dict(snapshot_id="wrong"),
            dict(files={"REPORT.md": files["REPORT.md"]}),
            dict(files=dict(files, **{"native.json": "wrong"})),
        ):
            marker.write_text(json.dumps(dict(report, **bad)))
            msg = self.call("--resume", "--stages", "data", ok=False)
            self.assertIn("report.json", msg)
            self.assertNotIn("Missing prerequisite", msg)
        marker.write_text(json.dumps(report))
        msg = self.call("--resume", "--stages", "data", ok=False)
        self.assertIn("views-cut.json", msg)
        self.assertNotIn("Missing prerequisite", msg)
        self.assertFalse((root / "workflow/views-cut.log").exists())

    def test_completed_batch_and_member_are_read_only_even_on_refresh(self):
        from crisp_qwen.core.hashing import digest
        from crisp_qwen.core.io import atomic_json
        from crisp_qwen.core.reports import runtime_id
        from crisp_qwen.workflow.plan import Plan
        from crisp_qwen.workflow.stages import Experiment

        self.make()
        self.call("--categories", "all", "--stages", "data", "--seeds", "7")
        batch = self.run_dir
        root = batch / "part"
        plan = root / "experiment.json"
        p = Plan(read(plan))
        # Small opaque outputs, bound to the real plan from the CPU source stage.
        for stage, groups in Experiment(root, p).stages.items():
            if stage == "data":
                continue
            for group in groups:
                for job in group:
                    for f in job.outputs:
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_text("fixture")
                    if stage == "report":
                        row = dict(
                            category="part",
                            method=p.method,
                            seed=7,
                            epochs=dict(loc=1),
                            selected=dict(pro=0.3),
                            final=dict(pro=0.2),
                        )
                        atomic_json(
                            root / "native.json",
                            dict(
                                category="part",
                                protocol=dict(
                                    dataset="visa",
                                    method=p.method,
                                    seeds=[7],
                                    paired=False,
                                    code=runtime_id(p.code),
                                ),
                                rows=[row],
                                plan_sha=digest(plan),
                                seeds_sha=digest(root / "native-seeds.csv"),
                            ),
                        )
                    atomic_json(
                        root / "workflow" / (job.key + ".json"),
                        dict(
                            stage=stage,
                            plan_sha=digest(plan),
                            snapshot_id=p.snapshot_id,
                            file_base="run",
                            files={str(f.relative_to(root)): digest(f) for f in job.outputs},
                        ),
                    )
        self.call("--resume")
        self.assertTrue((batch / "batch-receipt.json").is_file())

        def stamps():
            return {
                p.relative_to(batch): p.lstat().st_mtime_ns
                for p in batch.rglob("*")
                if not p.name.endswith(".lock")
            }

        before = stamps()
        for target in (batch, root):
            self.run_dir = target
            output = self.call("--resume", "--refresh-code")
            self.assertIn("--refresh-code", output)
            self.assertIn("verified", output)
            self.assertEqual(stamps(), before)
            self.assertIn("steps", self.call("--resume", "--steps", "42", "--stages", "data", ok=False))
        self.run_dir = batch
        self.assertIn("complete", self.call("--verify-batch"))
        self.assertIn("steps", self.call("--resume", "--keep-going", "--steps", "42", ok=False))
        self.assertEqual(stamps(), before)
        (root / "units/cohort.json").write_text("{}")
        self.assertIn("cohort.json", self.call("--resume", ok=False))
        (root / "workflow/report.json").write_text("{}")
        self.assertIn("report.json", self.call("--verify-batch", ok=False))

    def test_controller_death_clears_the_whole_job_group(self):
        for sig in (
            signal.SIGTERM,
            signal.SIGHUP,
            signal.SIGINT,
            *([signal.SIGKILL] if sys.platform == "linux" else []),
        ):
            with self.subTest(signal=sig):
                folder = self.dir / str(int(sig))
                folder.mkdir()
                script = folder / "sleep.py"
                script.write_text(
                    "import os,time,subprocess,sys\nfrom pathlib import Path\n"
                    "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(45)'])\n"
                    "Path(sys.argv[1]).write_text(str(os.getpid())+' '+str(p.pid))\ntime.sleep(45)\n"
                )
                controller = (
                    "from crisp_qwen.workflow.executors.local import Runner;from crisp_qwen.core.job import Job;from pathlib import Path;import sys;"
                    "p=Path(sys.argv[1]);(p/'workflow').mkdir();"
                    "Runner(p,['0'],['data'],False).group('data',[Job('slow',str(p/'sleep.py'),(p/'started',),(p/'out',))])"
                )
                proc = subprocess.Popen(
                    [sys.executable, "-c", controller, str(folder)],
                    env=self.env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                ids = []
                try:
                    deadline = time.monotonic() + 7
                    while not (folder / "started").exists() and time.monotonic() < deadline:
                        time.sleep(0.03)
                    ids = list(map(int, (folder / "started").read_text().split()))
                    proc.send_signal(sig)
                    self.assertNotEqual(proc.wait(timeout=15), 0)

                    def living(pid):
                        path = Path(f"/proc/{pid}/stat")
                        return path.exists() and path.read_text().split()[2] != "Z"

                    time.sleep(0.12)
                    self.assertFalse(any(living(i) for i in ids))
                    self.assertFalse((folder / "workflow/slow.json").exists())
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    if ids:
                        try:
                            os.killpg(ids[0], signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_resume_uses_its_copy_and_rejects_changed_snapshot(self):
        self.make()
        helper = self.dir / "crisp/unet_utils/data_loader.py"
        helper.parent.mkdir(parents=True)
        helper.write_text("a=1")
        self.call("--category", "part", "--stages", "data")
        helper.write_text("raise RuntimeError('mutated live dependency')")
        args = ("--category", "part", "--stages", "data", "--resume")
        self.call(*args)
        copy = self.run_dir / "code/crisp/unet_utils/data_loader.py"
        self.assertEqual(copy.read_text(), "a=1")
        copy.chmod(0o600)
        copy.write_text("a=3")
        self.assertIn("snapshot", self.call(*args, ok=False).lower())

    def test_category_and_batch_refresh_keep_receipts_and_history(self):
        self.make("aa")
        self.make("bb")
        helper = self.dir / "crisp/unet_utils/data_loader.py"
        helper.parent.mkdir(parents=True)
        helper.write_text("a=1")
        self.call("--categories", "all", "--stages", "data")
        batch = self.run_dir
        a, b = batch / "aa", batch / "bb"
        self.assertEqual((a / "code").resolve(), (batch / "code").resolve())
        self.assertFalse(os.path.isabs(os.readlink(a / "code")))
        before = read(a / "workflow/source.json")
        self.assertTrue(all(not Path(k).is_absolute() for k in before["files"]))
        (a / "code").unlink()  # simulate a v3 batch written without per-category links
        self.run_dir = a
        self.call("--resume", "--stages", "data")
        self.assertTrue((a / "code").is_symlink())
        helper.write_text("a=2")
        self.call("--resume", "--refresh-code", "--stages", "data")
        self.assertNotEqual((a / "code").resolve(), (b / "code").resolve())
        self.assertEqual(read(a / "workflow/source.json"), before)
        self.run_dir = batch
        self.call("--resume", "--stages", "data")
        self.call("--resume", "--stages", "data", "--refresh-code")
        self.call("--resume", "--stages", "data")
        for item in (a, b):
            plan = read(item / "experiment.json")
            self.assertEqual(len(plan["code_history"]), 1)
            self.assertEqual(plan["snapshot_id"], (batch / "code").resolve().name)
        self.assertIn("steps", self.call("--resume", "--stages", "data", "--steps", "1", ok=False))

    def test_move_batch_and_check_signed_files(self):
        self.make()
        self.call("--categories", "all", "--stages", "data")
        self.run_dir = self.run_dir.rename(self.dir / "moved")
        self.call("--resume", "--stages", "data")
        self.run_dir = self.run_dir / "part"
        self.call("--resume", "--stages", "data")
        (self.run_dir / "units/cohort.json").write_text("{}")
        self.assertIn("units/cohort.json", self.call("--resume", "--stages", "data", ok=False))

    def test_invalid_refresh_keeps_frozen_tree(self):
        self.make()
        self.call("--categories", "all", "--stages", "data")
        path = self.run_dir / "part"
        before = read(path / "experiment.json")
        self.call("--resume", "--stages", "data", "--steps", "1", "--refresh-code", ok=False)
        self.assertEqual(before, read(path / "experiment.json"))
        self.assertEqual((path / "code").resolve().name, before["snapshot_id"])
        self.assertEqual((self.run_dir / "code").resolve().name, before["snapshot_id"])

    def test_explicit_refresh_preserves_verified_receipts(self):
        self.make()
        helper = self.dir / "crisp/unet_utils/data_loader.py"
        helper.parent.mkdir(parents=True)
        helper.write_text("a=1")
        args = ("--category", "part", "--stages", "data")
        self.call(*args)
        old = read(self.run_dir / "workflow/source.json")
        helper.write_text("a=2")
        self.call(*args, "--resume", "--refresh-code")
        plan = read(self.run_dir / "experiment.json")
        self.assertNotEqual(old["snapshot_id"], plan["snapshot_id"])
        self.assertEqual(plan["code_history"][0]["changed"], ["crisp/unet_utils/data_loader.py"])
        self.assertEqual(old, read(self.run_dir / "workflow/source.json"))
        self.call(*args, "--resume")

    def test_dispatched_code_mismatch_cannot_start_a_job(self):
        from zipfile import ZipFile

        self.make("aa")
        self.call("--categories", "aa", "--export-workers", 1, "--stages", "data")
        plan = self.run_dir / "dispatch.json"
        bundle = plan.with_name("dispatch-code.zip")
        with ZipFile(bundle) as z:
            entries = {k: z.read(k) for k in z.namelist()}
        entries["scripts/experiment.py"] += b"# unexpected edit"
        with ZipFile(bundle, "w") as z:
            for k, b in entries.items():
                z.writestr(k, b)
        self.run_dir = self.dir / "worker"
        self.assertIn("Damaged worker file", self.call("--plan", plan, "--stages", "data", ok=False))
        self.assertFalse((self.run_dir / "aa").exists())

    def test_generating_masks_exposes_the_same_minimum(self):
        import numpy as np
        from research.t2i.t2i_mask_render import valid

        mask = np.zeros((256, 256), dtype=bool)
        mask[50, 100] = 1
        self.assertTrue(valid(mask))
        self.assertFalse(valid(mask, min_mask_area=2))
        mask[50, 101] = 1
        self.assertTrue(valid(mask, min_mask_area=2))

    def test_dispatch_manifest_can_travel_and_rejects_changed_protocol(self):
        import json

        self.make("aa")
        self.make("bb")
        self.call(
            "--categories", "all", "--export-workers", "2", "--seeds", "9", "11", "--stages", "data"
        )
        path = self.run_dir / "dispatch.json"
        self.assertTrue(path.is_file())
        self.assertFalse((self.run_dir / "aa").exists())
        self.run_dir = self.dir / "another-host"
        self.call("--plan", path, "--worker", "1/2", "--stages", "data")
        choice = read(self.run_dir / "bb/experiment.json")
        self.assertEqual(choice["seeds"], [9, 11])
        self.assertFalse((self.run_dir / "aa").exists())
        self.call("--plan", path, "--worker", "1/2", "--seeds", "12", "--stages", "data", ok=False)
        self.call("--plan", path, "--worker", "0/1", "--stages", "data", ok=False)
        payload = read(path)
        payload["payload"]["settings"]["seeds"] = [999]
        path.write_text(json.dumps(payload))
        self.call("--plan", path, "--worker", "0/2", "--stages", "data", ok=False)

    def test_archive_mode_uses_seeded_comparison_without_learning_the_legacy_default(self):
        result = self.call(
            "--category",
            "part",
            "--labels",
            "a",
            "b",
            "--conditions-from",
            self.masks,
            "--dry-run",
            "--stages",
            "eval",
        )
        self.assertEqual(result.count(" fit cls "), 5)
        self.assertEqual(result.count(" fit loc "), 5)
        self.assertNotIn("train-classification.py", result)

    def test_assemble_mask_bank_keeps_visible_supplements_and_rejects_shortage(self):
        import csv
        import zipfile

        bank = self.make()
        self.make(label="rare", n=2)
        Image.new("L", (256, 256)).save(bank / "0.png")
        spare = Image.new("L", (256, 256))
        spare.paste(255, (10, 10, 12, 13))
        spare.save(self.dir / "spare.png")
        archive = self.dir / "backup.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.write(bank / "1.png", "generated_mask/part/cut/30.png")
            z.write(self.dir / "spare.png", "generated_mask/part/cut/31.png")
        dest = self.dir / "assembled"
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "scripts/build_mask_bank.py"),
            "--dataset",
            "visa",
            "--root",
            str(self.source),
            "--masks",
            str(self.masks),
            "--out",
            str(dest),
            "--samples",
            "3",
            "--skip-unsupported",
        ]
        failure = subprocess.run(cmd, env=self.env, capture_output=True)
        self.assertNotEqual(failure.returncode, 0)
        self.assertFalse(dest.exists())
        fixed = subprocess.run(
            cmd + ["--supplement-zip", str(archive)], env=self.env, capture_output=True
        )
        self.assertEqual(fixed.returncode, 0, fixed.stderr)
        with (dest / "provenance.csv").open() as f:
            entries = list(csv.DictReader(f))
        self.assertEqual([r["bank"] for r in entries], ["main", "main", "zip"])
        self.assertEqual(entries[-1]["area"], "6")
        self.assertEqual(read(dest / "inventory.json")["skipped"], {"part/rare": 2})

    def test_auto_area_uses_training_only_and_builder_agrees(self):
        self.make()
        for i in range(2, 6):
            m = Image.new("L", (256, 256), 255)
            m.putpixel((0, 0), 0)
            m.save(self.source / f"part/ground_truth/cut/{i}.png")
        self.call(
            "--category", "part", "--stages", "data", "--min-mask-area", "auto", "--mask-policy", "valid"
        )
        item = read(self.run_dir / "units/cohort.json")["mask_inventory"]["cut"]
        self.assertEqual(
            (item["minimum"], item["real_area"]["count"], item["real_area"]["median"]), (2, 2, 16)
        )
        out = self.dir / "selected"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/build_mask_bank.py"),
                "--dataset",
                "visa",
                "--root",
                str(self.source),
                "--masks",
                str(self.masks),
                "--out",
                str(out),
                "--samples",
                "2",
                "--min-mask-area",
                "auto",
            ],
            env=self.env,
            check=True,
        )
        rows = read(self.run_dir / "units/cut/data/manifest.json")
        self.assertEqual(
            [f.read_bytes() for f in sorted((out / "part/cut").glob("*"))],
            [(self.masks / "part/cut" / r["mask"]).read_bytes() for r in rows],
        )

    def test_failed_category_does_not_hide_later_success(self):
        self.make("aa")
        self.make("bb")
        Image.new("L", (256, 256)).save(self.masks / "aa/cut/0.png")
        self.call("--categories", "aa", "bb", "--keep-going", "--stages", "data", ok=False)
        self.assertEqual(list(read(self.run_dir / "batch-failures.json")), ["aa"])
        self.assertTrue((self.run_dir / "bb/units/cohort.json").exists())
