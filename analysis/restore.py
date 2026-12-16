"""Verify historical Python sources and optionally restore missing files to a run tree."""

import argparse
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent


def restore(root=None, audit=None):
    archive = BASE / "archive"
    expected = {}
    for line in (BASE / "SHA256SUMS").read_text().splitlines():
        sha, rel = line.split("  ", 1)
        if rel in expected:
            raise ValueError(f"Duplicate path: {rel}")
        expected[rel] = sha
    if set(expected) != {p.relative_to(archive).as_posix() for p in archive.rglob("*.py")}:
        raise ValueError("Inventory differs from SHA256SUMS")
    if audit is not None:
        if not audit.is_dir():
            raise NotADirectoryError(audit)
        for path in sorted(audit.rglob("*.py")):
            rel = path.relative_to(audit).as_posix()
            if path.is_symlink() or expected.get(rel) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Unarchived or modified script: {rel}")
    pending = {}
    for rel, sha in expected.items():
        content = (archive / rel).read_bytes()
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError(f"Changed archive file: {rel}")
        if root is None:
            continue
        target = root / rel
        if root.resolve() not in target.resolve().parents or target.is_symlink():
            raise ValueError(f"Unsafe destination: {rel}")
        if target.exists():
            if target.read_bytes() != content:
                raise FileExistsError(f"Refusing to overwrite a different file: {target}")
        else:
            pending[target] = content
    for target, data in pending.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
    print(f"Verified {len(expected)} scripts, restored {len(pending)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--audit", type=Path, help="Flag unarchived or modified Python files in an outputs tree"
    )
    mode.add_argument(
        "--to", type=Path, help="Destination corresponding to outputs/ (default: verify only)"
    )
    args = p.parse_args()
    restore(args.to, args.audit)
