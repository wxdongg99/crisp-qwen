"""Pin the orchestrator and all of its child commands to one verified source tree."""

import ast
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from uuid import uuid4

from crisp_qwen.core.hashing import digest
from crisp_qwen.core.io import ROOT, atomic_json, atomic_target, locked, read, require, staged_dir

from crisp_qwen.workflow.collection import RECEIPT
from crisp_qwen.workflow.receipts import report_claim
from crisp_qwen.workflow.integrity import (
    VERSIONS,
    version_tree,
    MANIFEST,
    INTERNAL as INTERNAL,
    fingerprint,
    validate as validate,
)


def closure(repo, scripts, modules=()):
    """Walk local Python imports, including function-local imports, package initializers and CLI targets."""
    todo = [Path("scripts") / (name + ".py") for name in scripts]
    todo.extend(Path("src", *name.split(".")).with_suffix(".py") for name in modules)
    seen = set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        tree = ast.parse((repo / rel).read_bytes(), filename=str(rel))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                require(not n.level, f"Use absolute imports in {rel}")
                names = [n.module or ""] + [f"{n.module}.{s.name}" for s in n.names]
            elif isinstance(n, ast.Import):
                names = [s.name for s in n.names]
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "launch"
                and isinstance(n.args[0], ast.Constant)
            ):
                names = [n.args[0].value]
            else:
                continue
            for name in names:
                if not name.startswith("crisp_qwen."):
                    continue
                base = Path("src", *name.split("."))
                for file in [
                    base.with_suffix(".py"),
                    *(p / "__init__.py" for p in (base, *base.parents) if "crisp_qwen" in p.parts),
                ]:
                    if (repo / file).is_file() and file not in seen:
                        todo.append(file)
    return seen


def sources(root, parts, projection, crisp):
    entries = closure(root, ["experiment", *parts.scripts], parts.modules())
    entries.update([Path("tools/experiment"), Path("scripts/_entry.py")])
    entries.update(
        p.relative_to(root)
        for p in (root / "configs").rglob("*.json")
        if p.parent.name != "schemas" and not p.name.startswith("mvtec_mask_")
    )
    result = {str(rel): root / rel for rel in entries}
    if crisp:
        patterns = [
            "ldm/data/dataset_paths.py",
            "ldm/__init__.py",
            "ldm/data/__init__.py",
            "unet_utils/*.py",
            "train-classification.py",
            "train-localization.py",
        ]
        if projection == "lfp":
            patterns += ["ldm/**/*.py", "*.py"]
        for pattern in patterns:
            for f in crisp.glob(pattern):
                if f.is_file():
                    result[str(Path("crisp") / f.relative_to(crisp))] = f
    return result


def build(root, spec, projection, profile_path=None):
    from crisp_qwen.workflow.registry import resolve
    from crisp_qwen.workflow.provenance import revisions

    layout = spec["layout"]
    crisp = Path(os.environ["CRISP_REPO"]) if os.environ.get("CRISP_REPO") else None
    paths = sources(ROOT, resolve(spec), projection, crisp)
    if profile_path:
        paths["profile.json"] = Path(profile_path)
    hashes = {k: digest(v) for k, v in sorted(paths.items())}
    key = fingerprint(hashes)
    dest = root / VERSIONS / key
    if not dest.exists():
        with staged_dir(dest) as stage:
            for rel, src in paths.items():
                out = stage / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out)
                require(digest(out) == hashes[rel], f"Source changed while copying {rel}")
                out.chmod(0o555 if rel == "tools/experiment" else 0o444)
            atomic_json(
                stage / "manifest.json",
                dict(id=key, files=hashes, code=revisions(), layout=layout, projection=projection),
            )
    validate(dest)
    return dest


def pin(root, dest):
    link = root / (".code-" + uuid4().hex)
    link.symlink_to(os.path.relpath(dest, root), target_is_directory=True)
    link.replace(root / "code")


def pinned(root, plan):
    """Locate a legacy child without a link, but never substitute the batch's latest version."""
    tree = version_tree(root, plan["snapshot_id"])
    link = root / "code"
    if link.exists() or link.is_symlink():
        require(link.is_symlink() and link.resolve() == tree.resolve(), "Wrong frozen code link")
    validate(tree, plan["snapshot_id"])
    return tree


def export(root):
    with atomic_target(root / "dispatch-code.zip") as tmp, zipfile.ZipFile(
        tmp, "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for rel in [*validate(ROOT)["files"], "manifest.json"]:
            archive.write(ROOT / rel, rel)


def unpack(root, bundle, expected):
    require(len(expected) == 64 and all(c in "0123456789abcdef" for c in expected), "Invalid snapshot ID")
    dest = root / VERSIONS / expected
    if not dest.exists():
        with zipfile.ZipFile(bundle) as archive, staged_dir(dest) as stage:
            meta = json.loads(archive.read("manifest.json"))
            require(fingerprint(meta["files"]) == expected == meta["id"], "Dispatch snapshot mismatch")
            require(
                set(archive.namelist()) == set(meta["files"]) | {"manifest.json"}
                and len(archive.namelist()) == len(meta["files"]) + 1,
                "Unexpected snapshot members",
            )
            for rel, sha in meta["files"].items():
                local = Path(rel)
                require(
                    not local.is_absolute() and ".." not in local.parts and local.as_posix() == rel,
                    "Invalid snapshot path",
                )
                out = stage / local
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(archive.read(rel))
                require(digest(out) == sha, f"Damaged worker file: {rel}")
                out.chmod(0o555 if rel == "tools/experiment" else 0o444)
            atomic_json(stage / "manifest.json", meta)
    validate(dest, expected)
    return dest


def invocation(tree, argv, expected=None):
    tree = tree.resolve()
    validate(tree, expected)
    env = dict(
        os.environ,
        PYTHONPATH=str(tree / "src"),
        CRISP_REPO=str(tree / "crisp"),
        CRISP_SNAPSHOT=tree.name,
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.setdefault("QWEN_MODEL", str(ROOT / "models/Qwen-Image-2.1"))
    env.setdefault("TEXTURE_FIX_VAE", str(ROOT / "models/texture-fix-vae-for-qwen-image-2.1"))
    return [sys.executable, "-B", str(tree / "scripts/experiment.py"), *argv], env


def launch(tree, expected=None):
    cmd, env = invocation(tree, sys.argv[1:], expected)
    os.execve(sys.executable, cmd, env)


def bootstrap(args):
    """Enter frozen code, returning True only for a strictly read-only terminal refresh."""
    from crisp_qwen.data.spec import profile

    root = args.run
    if MANIFEST.is_file():
        validate(ROOT, os.getenv("CRISP_SNAPSHOT"))
        return
    if args.collect:
        return
    previous = read(root / "experiment.json") if (root / "experiment.json").is_file() else None
    expected = None
    if args.plan:
        from crisp_qwen.core.hashing import checksum

        dispatch = read(args.plan)
        require(checksum(dispatch["payload"]) == dispatch["sha256"], "Dispatch checksum mismatch")
        expected = dispatch["payload"].get("snapshot_id")
        if expected is None:
            return
    if args.refresh_code:
        require(
            args.resume
            and not (args.dry_run or args.plan or args.collect or args.export_workers)
            and (
                bool(args.categories)
                and (root / "batch.json").is_file()
                or previous
                and previous.get("version") == 3
                and not previous.get("dispatch_sha")
            ),
            "Refresh requires an existing local v3 run or batch and --resume",
        )
        if previous and report_claim(root):
            # Never run a task in the live checkout even if a terminal file disappears.
            return True
        if (root / RECEIPT).is_file():
            launch(root / "code")
    elif (root / "code").is_dir():
        launch(root / "code", expected or (previous or {}).get("snapshot_id"))
    elif previous:
        if previous.get("version", 1) == 3:
            tree = pinned(root, previous)
            if not args.dry_run:
                pin(root, tree)
            launch(tree, previous["snapshot_id"])
        return
    if args.dry_run:
        return
    require(not args.resume or previous or args.categories or args.plan, "No experiment to resume")
    require(
        not root.exists() or not any(x.name not in INTERNAL for x in root.iterdir()) or args.refresh_code,
        "Start in a fresh run directory",
    )
    with locked(root / ".snapshot.lock", wait=True):
        if (root / "code").is_dir() and not args.refresh_code:
            dest = root / "code"
        elif expected:
            dest = unpack(root, args.plan.with_name("dispatch-code.zip"), expected)
        else:
            dataset = args.dataset or (previous or {}).get("dataset", "zju")
            projection = args.projection or (previous or {}).get("projection", "area")
            if (
                args.refresh_code
                and not args.dataset
                and dataset.endswith(".json")
                and not Path(dataset).exists()
            ):
                dataset = str(pinned(root, previous) / "profile.json")
            dest = build(
                root, profile(dataset), projection, dataset if dataset.endswith(".json") else None
            )
        if not args.refresh_code and dest != root / "code":
            pin(root, dest)
    launch(dest, expected)
