"""Unit tests for the 3 Institutional Pillars:
1. Zero-Backfill Forward-Live Track Record evaluator (T -> T+1 strict grading)
2. 5-Asset US+UK LSE IBKR Broker Adapter (session filtering, sell-first, slippage bps)
3. All-Weather Macro Diversifier Portfolio (US+UK 75% + Gold-Trend GLD/BIL 25%, T+1)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.config import TARGET_ASSETS
from usuk_quant.engine.backtester import BacktestResult
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution.live_tracker import evaluate_forward_live_track_record
from usuk_quant.execution.ibkr_broker import (
    build_ibkr_rebalance_plan,
    compute_realized_slippage_bps,
    execute_ibkr_paper_session,
)


def test_forward_live_tracker_grades_t_plus_1_zero_backfill(tmp_path: Path):
    dates = pd.bdate_range("2026-01-05", periods=5)
    # TQQQ moves +10% on day 1->2, -10% on day 2->3
    # (each session opens at the prior close, so the whole move is intraday)
    tqqq_df = pd.DataFrame(
        {"open": [100.0, 100.0, 110.0, 99.0, 105.0], "close": [100.0, 110.0, 99.0, 105.0, 106.0]}, index=dates
    )
    bil_df = pd.DataFrame({"close": [100.0, 100.01, 100.02, 100.03, 100.04]}, index=dates)
    raw = {"TQQQ": tqqq_df, "BIL": bil_df}

    ledger = tmp_path / "signal_ledger.jsonl"
    # Day 0: 100% weight -> earns +10% on Day 1 (minus 10bp cost)
    # Day 1: 0% weight -> avoids -10% drop on Day 2 (earns BIL yield, minus 10bp exit cost)
    rows = [
        {"date": dates[0].strftime("%Y-%m-%d"), "asset_key": "TQQQ", "target_weight_pct": 100.0},
        {"date": dates[1].strftime("%Y-%m-%d"), "asset_key": "TQQQ", "target_weight_pct": 0.0},
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = evaluate_forward_live_track_record(raw, ledger_path=ledger, stance_ledger_path=tmp_path / "none.json")
    assert res["recorded_days"] == 2
    assert res["graded_forward_days"] == 2
    t_stat = res["per_asset"]["TQQQ"]
    assert t_stat["graded_days"] == 2
    assert t_stat["cum_return_pct"] > 9.0        # Caught +10% and dodged -10%!
    assert t_stat["bh_return_pct"] < 0.0         # B&H was -1.0% over same 2 days
    assert t_stat["alpha_pct"] > 10.0
    assert t_stat["hit_rate_pct"] == 100.0


def test_ibkr_broker_supports_all_5_us_uk_assets_and_slippage_audit(tmp_path: Path):
    snap = {
        "meta": {"market_date": "2026-12-24"},
        "portfolios": {
            "master_us_uk": {
                "latest_allocation_pct": {
                    "TQQQ": 35.0,
                    "SOXL": 0.0,
                    "QQQ5_L": 30.0,
                    "SOXL4_L": 0.0,
                    "SMH3_L": 0.0,
                    "CASH_BIL": 35.0,
                }
            }
        },
        "assets": {
            "TQQQ": {"live_signal": {"close": 50.0, "action_tag": "EARLY_REVERSAL_BUY"}},
            "SOXL": {"live_signal": {"close": 30.0, "action_tag": "BEAR_DEFENSE_CASH"}},
            "QQQ5_L": {"live_signal": {"close": 20.0, "action_tag": "EARLY_REVERSAL_BUY"}},
            "SOXL4_L": {"live_signal": {"close": 10.0, "action_tag": "BEAR_DEFENSE_CASH"}},
            "SMH3_L": {"live_signal": {"close": 15.0, "action_tag": "BEAR_DEFENSE_CASH"}},
        },
    }
    # UK-only routing should ONLY emit QQQ5_L (and never US TQQQ)
    uk_plans = build_ibkr_rebalance_plan(snap, cash_usd=100_000.0, holdings={}, market_filter="UK")
    assert [p.asset_key for p in uk_plans] == ["QQQ5_L"]
    assert uk_plans[0].exchange == "LSEETF"

    # Slippage sign check: paying above signal on BUY is positive (adverse) bps
    assert compute_realized_slippage_bps("BUY", 100.0, 100.10) == 10.0
    assert compute_realized_slippage_bps("SELL", 100.0, 99.75) == 25.0

    # End-to-end DRY_RUN execution + idempotency
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    led_path = tmp_path / "ibkr.json"
    opens = {"TQQQ": 50.0, "SOXL": 30.0, "QQQ5_L": 20.0, "SOXL4_L": 10.0, "SMH3_L": 15.0}
    r1 = execute_ibkr_paper_session(snap_path, opens, "2026-12-28", ledger_path=led_path, market_filter="ALL", dry_run=True)
    assert r1["mode"] == "DRY_RUN"
    assert r1["orders_executed"] == 2
    assert r1["holdings"]["TQQQ"] > 0 and r1["holdings"]["QQQ5_L"] > 0
    assert r1["slippage_summary"]["us_avg_bps"] == 10.0
    assert r1["slippage_summary"]["uk_avg_bps"] == 25.0

    # Re-running same date MUST be idempotent (0 duplicate orders)
    r2 = execute_ibkr_paper_session(snap_path, opens, "2026-12-28", ledger_path=led_path, market_filter="ALL", dry_run=True)
    assert r2["orders_executed"] == 0


def test_all_weather_gold_diversifier_allocates_gld_in_uptrend_and_respects_cap():
    dates = pd.bdate_range("2024-01-02", periods=160)
    # Rising GLD trend (above SMA100 & ROC20 > 0)
    gld_df = pd.DataFrame({"open": np.linspace(180.0, 240.0, 160), "close": np.linspace(180.0, 240.0, 160)}, index=dates)
    bil_df = pd.DataFrame({"close": np.linspace(91.0, 93.0, 160)}, index=dates)

    # Mock single-asset BacktestResult with 100% conviction weight
    eq = pd.Series(np.linspace(1.0, 1.5, 160), index=dates)
    zeros = pd.Series(np.zeros(160), index=dates)
    tqqq_spec = TARGET_ASSETS[0]
    feat = pd.DataFrame(
        {"a_open": np.linspace(40.0, 60.0, 160), "a_close": np.linspace(40.0, 60.0, 160), "u_roc20_pct": np.full(160, 5.0)},
        index=dates,
    )
    res = BacktestResult(
        metrics={},
        equity_curve=eq,
        bh_curve=eq,
        underlying_curve=eq,
        pure_cash_curve=eq,
        drawdown_curve=zeros,
        bh_drawdown_curve=zeros,
        weights=np.ones(160, dtype=float),
        action_tags=["TREND_HOLD"] * 160,
        reasons=[""] * 160,
        stop_prices=np.full(160, np.nan),
        trades=[],
        stress_breakdown=[],
    )

    port = build_multi_asset_portfolio(
        name="All-Weather Test",
        description="Test",
        asset_specs=[tqqq_spec],
        results_by_key={"TQQQ": res},
        features_by_key={"TQQQ": feat},
        cash_df=bil_df,
        gold_df=gld_df,
        core_equity_cap=0.75,
    )
    alloc = port["latest_allocation_pct"]
    assert alloc["TQQQ"] == 75.0
    assert alloc["GLD_GOLD"] == 25.0
    assert alloc["CASH_BIL"] == 0.0
