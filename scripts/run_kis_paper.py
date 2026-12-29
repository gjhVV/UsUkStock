#!/usr/bin/env python3
"""CLI entrypoint for KIS (한국투자증권) paper-trading execution optimizer."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from usuk_quant.execution.kis_paper import KISExecutionPolicy, execute_paper_plan


def main() -> None:
    parser = argparse.ArgumentParser(description="UsUkStock KIS VTS Paper-Trading Optimizer (TQQQ & SOXL only)")
    parser.add_argument("--portfolio", choices=["us_core"], default="us_core")
    parser.add_argument("--capital", type=float, default=float(os.getenv("KIS_INITIAL_CAPITAL", "100000")))
    parser.add_argument("--live-vts", action="store_true", help="Send orders to KIS VTS API when credentials exist")
    args = parser.parse_args()

    env_dry = os.getenv("KIS_DRY_RUN", "true").strip().lower() in ("1", "true", "yes", "on")
    dry_run = False if args.live_vts else env_dry

    policy = KISExecutionPolicy(
        portfolio_mode=args.portfolio,
        initial_capital_usd=args.capital,
        dry_run=dry_run,
    )
    summary = execute_paper_plan(policy=policy)
    print(f"=== KIS Paper Execution ({summary['market_date']} | {summary['mode']} | {summary['portfolio_mode']}) ===")
    print(f"Cash USD: ${summary['cash_usd']:,.2f} | Holdings: {summary['holdings']}")
    for o in summary["orders"]:
        print(f"  - {o['side']:4s} {o['ticker']:8s} x{o['qty']} @ ${o['limit_price']:.2f} [{o['channel']}] -> {o['status']} ({o['reason']})")
        if o["status"] == "REJECTED_KIS_VTS":
            # 실패로 끝내면 워크플로의 원장 커밋 단계가 건너뛰어지므로 오류 주석만 남긴다
            print(f"::error title=KIS 주문 거절::{o['side']} {o['ticker']} x{o['qty']}: {o['broker_msg']}")
    if not summary["orders"]:
        print("  - 주문 없음 (리밸런싱 데드밴드 이내 또는 현금 대기)")


if __name__ == "__main__":
    main()
