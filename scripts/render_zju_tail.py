"""Compatibility entry point. See zju_cfg for the shared bank renderer."""

from zju_cfg import inputs, label, main, run, scales

__all__ = ["inputs", "label", "run", "scales"]


if __name__ == "__main__":
    main()
