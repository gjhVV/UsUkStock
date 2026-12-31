#!/usr/bin/env python3
"""Run 5-asset US+UK LSE IBKR Paper Trader with MarketClock session routing."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.config import TARGET_ASSETS  # noqa: E402
from usuk_quant.data.fetcher import fetch_session_open  # noqa: E402
from usuk_quant.execution.ibkr_broker import execute_ibkr_paper_session  # noqa: E402
from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH  # noqa: E402
from usuk_quant.scheduler.market_clock import is_market_open  # noqa: E402


def tradable_market(requested: str, now_utc: datetime) -> Optional[str]:
    """Narrow the requested market to the exchanges open right now; None when nothing can trade."""
    wanted = ("US", "UK") if requested in ("AUTO", "ALL") else (requested,)
    exchanges = {"US": "XNYS", "UK": "XLON"}
    open_now = [m for m in wanted if is_market_open(exchanges[m], now_utc)]
    if not open_now:
        return None
    return "ALL" if len(open_now) == 2 else open_now[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="UsUkStock 5-Asset US+UK IBKR Paper Trader")
    parser.add_argument("--snapshot", type=Path, default=DASHBOARD_SNAPSHOT_PATH)
    parser.add_argument("--market", choices=("AUTO", "ALL", "US", "UK"), default="AUTO")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    market_filter = tradable_market(args.market, now_utc)
    if market_filter is None:
        print(f"요청 시장({args.market})이 모두 폐장 중이라 체결하지 않고 장부를 그대로 둡니다.")
        return 0

    session_date = now_utc.strftime("%Y-%m-%d")
    traded = [a for a in TARGET_ASSETS if market_filter in ("ALL", a.market)]
    fetched = {a.key: fetch_session_open(a.ticker, session_date) for a in traded}
    opens = {key: px for key, px in fetched.items() if px is not None}
    if len(opens) < len(fetched):
        print(f"당일 시가가 아직 없어 이번에는 체결하지 않는 종목: {sorted(set(fetched) - set(opens))}")

    res = execute_ibkr_paper_session(
        snapshot_path=args.snapshot,
        open_prices=opens,
        session_date=session_date,
        market_filter=market_filter,
        dry_run=True if args.dry_run else None,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
