"""Safe set names."""

import re


def valid_name(name):
    return bool(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]*", name)) and name not in {
        "base",
        "test",
        "test_rows",
    }
