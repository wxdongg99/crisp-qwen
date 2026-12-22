#!/usr/bin/env python3
"""Fetch ModelScope files directly over a physical Linux interface, with no proxy fallback."""

import argparse
import ipaddress
import os
from pathlib import Path
import socket
import sys

ENDPOINT = "https://modelscope.cn"


def physical(name):
    return (
        name
        and Path(name).name == name
        and name not in (".", "..")
        and (Path("/sys/class/net") / name / "device").exists()
    )


def default_interface():
    """Prefer the lowest-metric physical default route, excluding TUN/VPN devices."""
    routes = Path("/proc/net/route").read_text().splitlines()[1:]
    candidates = [
        (int(cols[6]), cols[0])
        for line in routes
        if (cols := line.split())
        and cols[1] == cols[7] == "00000000"
        and int(cols[3], 16) & 1
        and physical(cols[0])
    ]
    if not candidates:
        raise RuntimeError("No physical IPv4 default route. Refusing to download.")
    return min(candidates)[1]


def direct_only(interface):
    """Apply to this CLI process only, before importing the Python ModelScope SDK."""
    if not physical(interface) or not hasattr(socket, "SO_BINDTODEVICE"):
        raise RuntimeError(f"Cannot verify physical Linux interface {interface!r}")
    device = interface.encode() + b"\0"
    for key in list(os.environ):
        if key.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            del os.environ[key]
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"

    def bind(event, args):
        if event != "socket.connect":
            return
        sock, address = args
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        if not ipaddress.ip_address(address[0]).is_global:
            raise OSError("Refusing a private, loopback or fake-IP destination")
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, device)
        if sock.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 256) != device:
            raise OSError("Network interface was not pinned")

    sys.addaudithook(bind)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="Qwen/Qwen-Image-2.1")
    p.add_argument("--local-dir", type=Path)
    p.add_argument("--revision", default="master")
    p.add_argument("--interface", help="Physical NIC, default: best physical IPv4 route")
    p.add_argument("--include", nargs="+", help="ModelScope file patterns, e.g. vae/*")
    args = p.parse_args()
    interface = args.interface or default_interface()
    direct_only(interface)
    print(f"ModelScope direct only via {interface}", flush=True)
    from modelscope import snapshot_download

    dest = args.local_dir or Path("models") / args.repo.split("/")[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        args.repo,
        revision=args.revision,
        local_dir=str(dest),
        endpoint=ENDPOINT,
        allow_patterns=args.include,
    )
    print(path)


if __name__ == "__main__":
    main()
