"""The ModelScope CLI must fail closed instead of consuming a proxy quota."""

import os
from pathlib import Path
import socket
import unittest
from unittest.mock import Mock, patch

from crisp_qwen.cli.download import default_interface, direct_only


@unittest.skipUnless(hasattr(socket, "SO_BINDTODEVICE"), "Linux direct downloader")
class DownloadTests(unittest.TestCase):
    def test_prefers_physical_default_route_and_rejects_tunnel(self):
        table = (
            "Iface Destination Gateway Flags RefCnt Use Metric Mask\n"
            "tun0 00000000 00000000 0003 0 0 1 00000000\n"
            "eth1 00000000 00000000 0003 0 0 200 00000000\n"
            "eth0 00000000 00000000 0003 0 0 100 00000000\n"
        )
        with patch.object(Path, "read_text", return_value=table), patch(
            "crisp_qwen.cli.download.physical", side_effect=lambda name: name.startswith("eth")
        ):
            self.assertEqual(default_interface(), "eth0")
            with self.assertRaises(RuntimeError):
                direct_only("tun0")
        with patch.object(Path, "read_text", return_value=table), patch(
            "crisp_qwen.cli.download.physical", return_value=False
        ):
            with self.assertRaises(RuntimeError):
                default_interface()

    def test_every_connection_is_bound_or_rejected(self):
        with patch.dict(
            os.environ, {"HTTPS_PROXY": "bad", "http_proxy": "bad", "ALL_PROXY": "bad"}
        ), patch("crisp_qwen.cli.download.physical", return_value=True), patch(
            "sys.addaudithook"
        ) as install:
            direct_only("eth0")
            self.assertEqual(os.environ["NO_PROXY"], "*")
            for name in ("HTTPS_PROXY", "http_proxy", "ALL_PROXY"):
                self.assertNotIn(name, os.environ)
            bind = install.call_args.args[0]
            sock = Mock(family=socket.AF_INET)
            sock.getsockopt.return_value = b"eth0\0"
            bind("socket.connect", (sock, ("39.99.133.195", 443)))
            sock.setsockopt.assert_called_once_with(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"eth0\0")
            for host in ("198.18.0.42", "127.0.0.1", "10.0.0.1"):
                with self.assertRaises(OSError):
                    bind("socket.connect", (sock, (host, 443)))
            sock.getsockopt.return_value = b"tun0\0"
            with self.assertRaises(OSError):
                bind("socket.connect", (sock, ("39.99.133.195", 443)))
            sock.setsockopt.side_effect = PermissionError
            with self.assertRaises(PermissionError):
                bind("socket.connect", (sock, ("39.99.133.195", 443)))
