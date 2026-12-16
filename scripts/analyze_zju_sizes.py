"""Compatibility entry point for the frozen pilot protocol."""

from legacy.analyze_zju_sizes import analyze, main

__all__ = ["analyze"]

if __name__ == "__main__":
    main()
