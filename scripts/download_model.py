#!/usr/bin/env python3
"""Download the official Qwen-Image-2.1 weights with ModelScope."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="Qwen/Qwen-Image-2.1")
    p.add_argument("--local-dir", default="models/Qwen-Image-2.1")
    p.add_argument("--revision", default="master")
    args = p.parse_args()
    from modelscope import snapshot_download

    Path(args.local_dir).parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        args.repo, revision=args.revision, local_dir=args.local_dir)
    print(path)


if __name__ == "__main__":
    main()
