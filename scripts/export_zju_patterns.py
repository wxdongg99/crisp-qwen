"""Publish a four-pattern, inference-only directory without copying the Qwen base or optimizer."""

import argparse
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from zju_common import digest, require
from zju_compact import DELTA
from zju_routes import resolve_routes


def export(root, dest, step):
    config, routes = resolve_routes(root, step)
    require(config.get("storage") == "compact", "Expected compact checkpoints")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".patterns-") as temp:
        staged = Path(temp) / "models"
        files = {}
        for label, route in routes.items():
            source = Path(route["checkpoint"])
            out = staged / label / source.name
            out.mkdir(parents=True)
            shutil.copyfile(source.parent / "config.json", out.parent / "config.json")
            shutil.copyfile(source / "validation.json", out / "validation.json")
            (out.parent / "latest").write_text(source.name)
            # Each immutable export is shared by inode on a single filesystem.
            try:
                os.link(source / DELTA, out / DELTA)
                linked = True
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
                    raise
                shutil.copyfile(source / DELTA, out / DELTA)
                linked = False
            require(digest(out / DELTA) == route["weight_sha"], f"Changed export {label}")
            files[label] = dict(
                path=str((out / DELTA).relative_to(staged)),
                sha256=route["weight_sha"],
                size=(out / DELTA).stat().st_size,
                hardlinked=linked,
            )
        resolve_routes(staged)
        report = dict(
            step=next(iter(routes.values()))["step"],
            model=config["model"],
            initial=config["initial"],
            prompt=config["prompt"],
            files=files,
            bytes=sum(f["size"] for f in files.values()),
        )
        (staged / "bundle.json").write_text(json.dumps(report, indent=2))
        staged.rename(dest)
    print("inference-only", dest, report["bytes"], "bytes")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--step", type=int)
    export(**vars(parser.parse_args()))
