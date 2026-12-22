"""Compatibility entry for the original Grid/Leather packed panels."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from crisp_qwen.evaluation.native.panel import pack as pack_panel
from crisp_qwen.core.io import locked, read
from compare import CATEGORIES, METHODS


def args_for(c, m):
    return SimpleNamespace(mvtec_path=str(Path("inputs") / c / "mvtec-input"), generated_data_path=m)


def pack(c, m):
    pack_panel(
        c,
        m,
        view=args_for(c, m).mvtec_path,
        generated=m,
        base=Path("packed") / c / m,
        labels=read("checks/classes.json")[c],
        samples=500,
        expected={"grid": (40, 61), "leather": (63, 95)}[c],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("category", choices=CATEGORIES)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    c, m = args.category, args.method
    with locked(Path("packed") / c / (m + ".lock")):
        if not (Path("packed") / c / m / "index.json").is_file():
            pack(c, m)
