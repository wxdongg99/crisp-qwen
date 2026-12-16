"""Compatibility entry point for the frozen pilot protocol."""

from legacy.verify_zju_pilot import main, pixel_ap, verify, verify_inputs

__all__ = ["verify", "verify_inputs", "pixel_ap"]

if __name__ == "__main__":
    main()
