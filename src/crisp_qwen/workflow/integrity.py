"""Check a snapshot without importing the orchestrator or loading runtime libraries."""

import hashlib
import json
from crisp_qwen.core.io import ROOT, read, require
from crisp_qwen.core.hashing import digest

MANIFEST = ROOT / "manifest.json"
VERSIONS = "code_versions"
INTERNAL = {VERSIONS, ".snapshot.lock", "code"}


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def differing(before, after):
    """Name the entries behind a mismatch, so that an operator can see what changed."""
    return sorted(
        k
        for k in before.keys() | after.keys()
        if k not in before or k not in after or before[k] != after[k]
    )


def validate(tree, expected=None):
    """Verify before re-exec and also before each job. A stray module could shadow a dependency."""
    tree = tree.resolve()
    meta = read(tree / "manifest.json")
    key = fingerprint(meta["files"])
    require(key == meta["id"] == tree.name and expected in (None, key), "Snapshot identity mismatch")
    actual = {}
    for p in tree.rglob("*"):
        require(not p.is_symlink(), f"Snapshot link: {p}")
        if p.is_file() and p != tree / "manifest.json":
            actual[str(p.relative_to(tree))] = digest(p)
    changed = differing(meta["files"], actual)
    require(not changed, f"Changed snapshot files: {changed[:5]}")
    return meta
