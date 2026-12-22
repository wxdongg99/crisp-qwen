"""Check a snapshot without importing the orchestrator or loading runtime libraries."""

import hashlib
import json
from pathlib import Path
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


def output_map(root, receipt):
    """New receipts use paths under the run. Read old absolute keys only at the original root."""
    entries = receipt["files"]
    require(entries, "Empty output receipt")
    if receipt.get("file_base") == "run":
        require(
            all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in entries),
            "Unsafe output path",
        )
        return entries
    try:
        return {str(Path(k).relative_to(root)): v for k, v in entries.items()}
    except ValueError as exc:
        raise ValueError(
            "Legacy receipt has absolute paths outside this run. Was the run directory moved?"
        ) from exc


def version_tree(root, key):
    """A child may own its tree or share its parent's named immutable version."""
    require(
        isinstance(key, str) and len(key) == 64 and all(c in "0123456789abcdef" for c in key),
        "Invalid snapshot ID",
    )
    tree = root / VERSIONS / key
    parent = root.parent / VERSIONS / key
    if not tree.is_dir() or (root / "code").resolve() == parent:
        batch = root.parent / "batch.json"
        if batch.is_file() and root.name in read(batch)["categories"]:
            tree = parent
    require(tree.is_dir() and not tree.is_symlink(), f"Missing frozen code for this run: {key}")
    return tree
