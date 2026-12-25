#!/usr/bin/env python3
"""Convenience runner for GitHub Actions and local execution."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
