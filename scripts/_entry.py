"""Bootstrap a CLI without installing either conda environment."""

from pathlib import Path
import os
import runpy
import sys


def launch(module):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    if module == "crisp_qwen.workflow.entry" and not (root / "manifest.json").is_file():
        # Re-enter a saved tree before importing any live workflow or dataset code.
        import argparse

        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--run", type=Path)
        parser.add_argument("--refresh-code", action="store_true")
        parser.add_argument("--collect", nargs="+")
        parser.add_argument("--verify-batch", action="store_true")
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--worker", default="0/1")
        options, rest = parser.parse_known_args()
        if any(
            arg.startswith("--ref") and "--refresh-code".startswith(arg.split("=")[0]) for arg in rest
        ):
            parser.error("unrecognized arguments: use the full --refresh-code option")
        if (
            options.run
            and not options.refresh_code
            and not options.collect
            and not options.verify_batch
            and not (options.run / "batch-receipt.json").exists()
            and (options.run / "code").is_dir()
        ):
            from crisp_qwen.workflow.snapshot import launch
            from crisp_qwen.core.io import read

            plan = options.run / "experiment.json"
            expected = read(plan).get("snapshot_id") if plan.is_file() else None
            try:
                tree = options.run / "code"
                if options.resume and not (tree / "src/crisp_qwen/workflow/receipts.py").is_file():
                    # Old snapshots are immutable. Check report claims before handing off to them.
                    from crisp_qwen.workflow.entry import check_legacy_reports

                    check_legacy_reports(options.run.resolve(), options.worker)
                launch(tree, expected)
            except (OSError, ValueError) as exc:
                raise SystemExit(f"experiment: {exc}") from exc
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    torch = sys.modules.get("torch")
    peak = os.environ.get("CRISP_PEAK_FILE")
    if peak and torch is not None and torch.cuda.is_initialized():
        Path(peak).write_text(str(torch.cuda.max_memory_allocated() / 2**20))
