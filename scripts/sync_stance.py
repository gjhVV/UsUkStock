#!/usr/bin/env python3
"""Sync latest UsUkStock US target weights to Stance (stance/1) leaderboard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH  # noqa: E402
from usuk_quant.execution.stance_client import sync_snapshot_to_stance  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync UsUkStock US target weights to Stance")
    parser.add_argument("--snapshot", type=Path, default=DASHBOARD_SNAPSHOT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = sync_snapshot_to_stance(args.snapshot, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
