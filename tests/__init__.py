"""Keep local test imports unambiguous across the two Python environments."""

import sys
import unittest


def require_qwen():
    if sys.version_info < (3, 11):
        raise unittest.SkipTest("The pinned Qwen training stack uses Python 3.11+")
