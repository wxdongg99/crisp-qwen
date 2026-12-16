"""Compatibility entry point for the frozen pilot protocol."""

from legacy.zju_probe_data import build, main

__all__ = ["build"]

if __name__ == "__main__":
    main()
