#!/usr/bin/env python3
"""Compatibility entry point for the direct RealViformer upscale CLI."""
from __future__ import annotations

import sys

from enhancia_realviformer.cli import main, maybe_reexec

if __name__ == "__main__":
    args = ["upscale", *sys.argv[1:]]
    maybe_reexec(args)
    raise SystemExit(main(args))
