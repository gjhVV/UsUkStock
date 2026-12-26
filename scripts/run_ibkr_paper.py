#!/usr/bin/env python3
"""Run 5-asset US+UK LSE IBKR Paper Trader with MarketClock session routing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.execution.ibkr_broker import execute_ibkr_paper_session  # noqa: E402
from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH  # noqa: E402
from usuk_quant.scheduler.market_clock import get_market_clock_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="UsUkStock 5-Asset US+UK IBKR Paper Trader")
    parser.add_argument("--snapshot", type=Path, default=DASHBOARD_SNAPSHOT_PATH)
    parser.add_argument("--market", choices=("AUTO", "ALL", "US", "UK"), default="AUTO")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    market_filter = args.market
    if market_filter == "AUTO":
        clk = get_market_clock_status()
        if clk.uk_open and not clk.us_open:
            market_filter = "UK"
        elif clk.us_open and not clk.uk_open:
            market_filter = "US"
        else:
            market_filter = "ALL"

    res = execute_ibkr_paper_session(
        snapshot_path=args.snapshot,
        market_filter=market_filter,
        dry_run=True if args.dry_run else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
