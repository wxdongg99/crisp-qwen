"""Git metadata is descriptive for frozen runs and authoritative for older plans."""

import os
import hashlib
import subprocess
from pathlib import Path
from crisp_qwen.core.io import ROOT, read, require
from crisp_qwen.core.hashing import digest


def revision(repo, patterns):
    """Record commit and local edits. Also bind imported runtime modules outside Git checkouts."""
    repo = Path(repo)

    def git(*args):
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    commit = git("rev-parse", "HEAD") if (repo / ".git").exists() else None
    paths = sorted({p for pattern in patterns for p in repo.glob(pattern) if p.is_file()})
    checksum = hashlib.sha256()
    for path in paths:
        checksum.update(str(path.relative_to(repo)).encode() + b"\0" + digest(path).encode())
    status = git("status", "--porcelain", "--untracked-files=normal") if commit else None
    return dict(
        commit=commit, dirty=bool(status) if status is not None else None, source_sha=checksum.hexdigest()
    )


def revisions(tree=ROOT):
    if (tree / "manifest.json").is_file():
        manifest = read(tree / "manifest.json")
        info = dict(manifest["code"], snapshot={"id": manifest["id"]})
    else:
        info = checkout_revisions(tree)
    expected = os.environ.get("CRISP_COMMIT")
    if expected:
        actual = info.get("crisp", {}).get("commit")
        require(
            expected == actual, f"CRISP_COMMIT expects {expected}, found {actual or 'no Git revision'}"
        )
    return info


def checkout_revisions(tree):
    info = {
        "qwen": revision(
            tree, ["src/**/*.py", "scripts/**/*.py", "tools/experiment", "configs/**/*.json"]
        )
    }
    if os.environ.get("CRISP_REPO"):
        info["crisp"] = revision(
            os.environ["CRISP_REPO"], ["train-*.py", "unet_utils/*.py", "ldm/data/dataset_paths.py"]
        )
    return info
