"""Compatibility entry point for the frozen pilot protocol."""

from legacy.score_zju_edits import diagnostics, main, pixels, score

__all__ = ["score", "diagnostics", "pixels"]

if __name__ == "__main__":
    main()
