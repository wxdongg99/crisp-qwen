"""Count physical Python lines, including blanks, comments and docstrings, excluding upstream code."""

import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from crisp_qwen.workflow.registry import LAYOUTS  # noqa: E402
from crisp_qwen.workflow.snapshot import sources  # noqa: E402


def lines(paths):
    return sum(len(path.read_bytes().splitlines()) for path in paths)


def totals():
    files = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
        )
        .decode()
        .split("\0")
    )
    own = {
        root / f
        for f in files
        if f.endswith(".py") and not f.startswith("third_party/") and (root / f).is_file()
    }
    library = {p for p in own if "src" == p.relative_to(root).parts[0] and p.parent.name != "cli"}
    product = set(sources(root, LAYOUTS["anomalydiffusion"], "area", None).values())
    product.add(root / "src/crisp_qwen/data/masks/builder.py")
    return dict(
        library=lines(library),
        product=lines(library & product),
        scripts=lines(p for p in own if p.parent == root / "scripts"),
        all_python=lines(own),
    )


if __name__ == "__main__":
    print(json.dumps(totals()))
