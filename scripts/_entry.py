"""Bootstrap a CLI without installing either conda environment."""

from pathlib import Path
import runpy
import sys


def launch(module):
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
