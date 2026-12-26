#!/usr/bin/env python3
"""Send daily UsUkStock AI Quant Korean briefing to Telegram."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH  # noqa: E402
from usuk_quant.execution.telegram_notifier import send_telegram_brief  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Send daily UsUkStock briefing to Telegram")
    parser.add_argument("--snapshot", type=Path, default=DASHBOARD_SNAPSHOT_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = send_telegram_brief(args.snapshot, dry_run=args.dry_run)
    if result.get("mode") == "DRY_RUN":
        print(result["preview"])
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
