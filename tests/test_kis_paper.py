"""Unit tests for KIS (한국투자증권) VTS paper-trading optimizer."""

from __future__ import annotations

import json
from pathlib import Path

from usuk_quant.execution.kis_paper import (
    KISExecutionPolicy,
    build_rebalance_plan,
    execute_paper_plan,
)


def _mock_snapshot() -> dict:
    return {
        "schema_version": "1.0.0",
        "meta": {
            "market_date": "2026-12-24",
            "asset_order": ["TQQQ", "SOXL", "QQQ5_L"],
        },
        "assets": {
            "TQQQ": {
                "live_signal": {
                    "ticker": "TQQQ",
                    "close": 50.0,
                    "day_change_pct": 1.2,
                    "target_weight_pct": 75.0,
                    "stop_price": 42.0,
                    "action_badge": "⚡ 바닥전환 선제매수",
                    "action_tag": "EARLY_REVERSAL_BUY",
                }
            },
            "SOXL": {
                "live_signal": {
                    "ticker": "SOXL",
                    "close": 40.0,
                    "day_change_pct": -1.5,
                    "target_weight_pct": 0.0,
                    "stop_price": None,
                    "action_badge": "💵 현금 방어 (BIL)",
                    "action_tag": "BEAR_DEFENSE_CASH",
                }
            },
            "QQQ5_L": {
                "live_signal": {
                    "ticker": "QQQ5.L",
                    "close": 2.0,
                    "day_change_pct": 0.5,
                    "target_weight_pct": 25.0,
                    "stop_price": None,
                    "action_badge": "🚀 추세 매수진입",
                    "action_tag": "TREND_ENTRY",
                }
            },
        },
        "portfolios": {
            "us_core": {
                "latest_allocation_pct": {"TQQQ": 75.0, "SOXL": 0.0, "CASH_BIL": 25.0}
            },
            "master_us_uk": {
                "latest_allocation_pct": {"TQQQ": 50.0, "SOXL": 0.0, "QQQ5_L": 25.0, "CASH_BIL": 25.0}
            },
        },
    }


def test_sell_first_and_tqqq_soxl_only_routing():
    snap = _mock_snapshot()
    # Currently holding SOXL (needs full exit) and 0 TQQQ / 0 QQQ5_L
    # Even if master_us_uk is passed, UK assets (QQQ5_L) must NEVER be included in KIS orders
    holdings = {"SOXL": 1000}  # $40,000
    cash = 60000.0             # Total equity = $100,000
    policy = KISExecutionPolicy(portfolio_mode="master_us_uk", limit_buffer_bps=15.0)

    orders = build_rebalance_plan(snap, holdings, cash, policy)
    assert len(orders) == 2
    assert {o.asset_key for o in orders} == {"SOXL", "TQQQ"}
    # SELL must come before BUY so cash is freed first
    assert orders[0].side == "SELL" and orders[0].asset_key == "SOXL"
    assert orders[0].channel == "KIS_VTS" and orders[0].excd == "AMEX"
    assert orders[0].limit_price < 40.0

    assert orders[1].side == "BUY" and orders[1].asset_key == "TQQQ"
    assert orders[1].channel == "KIS_VTS" and orders[1].excd == "NASD"
    assert orders[1].limit_price > 50.0


def test_deadband_and_gap_up_guard():
    snap = _mock_snapshot()
    # TQQQ already ~74% ($74k / $100k), target is 75% -> delta 1% < 12% deadband -> 0 orders
    holdings = {"TQQQ": 1480}
    cash = 26000.0
    orders = build_rebalance_plan(snap, holdings, cash, KISExecutionPolicy(portfolio_mode="us_core"))
    assert orders == []

    # Gap-up > 6% blocks fresh buy unless DIP_SNIPER_BUY
    snap["assets"]["TQQQ"]["live_signal"]["day_change_pct"] = 7.5
    orders_gap = build_rebalance_plan(snap, {}, 100000.0, KISExecutionPolicy(portfolio_mode="us_core"))
    assert orders_gap == []


def test_dry_run_execution_and_idempotency(tmp_path: Path):
    snap_path = tmp_path / "snap.json"
    ledger_path = tmp_path / "ledger.json"
    snap_path.write_text(json.dumps(_mock_snapshot()), encoding="utf-8")

    policy = KISExecutionPolicy(portfolio_mode="us_core", initial_capital_usd=100000.0, dry_run=True)
    res1 = execute_paper_plan(snapshot_path=snap_path, ledger_path=ledger_path, policy=policy)
    assert res1["mode"] == "DRY_RUN"
    assert res1["holdings"]["TQQQ"] > 0
    assert res1["cash_usd"] >= 0.0
    assert res1["orders"][0]["status"] == "SIMULATED_DRY_RUN"

    # Re-running on same market_date must be idempotent (0 duplicate fills)
    res2 = execute_paper_plan(snapshot_path=snap_path, ledger_path=ledger_path, policy=policy)
    assert res2["holdings"] == res1["holdings"]
    assert res2["cash_usd"] == res1["cash_usd"]
