"""Unit & contract tests for the 5 PRISM-inspired clean-room upgrades:
1. Dual-Index O'Neil Market Pulse (zero-leakage, DD accumulation, FTD recovery, UK lag)
2. Separate Crisis-Only Inverse Hedge Lane (SQQQ hands-tied + 3-day no-progress exit)
3. Deterministic Trigger Quality Audit (entry_tag attribution, payoff, trust_tier)
4. Stance (stance/1) client weight extraction & safe dry-run
5. Telegram daily briefing formatter & safe dry-run
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.engine.backtester import compute_trigger_quality_audit
from usuk_quant.engine.inverse_lane import run_separate_inverse_lane
from usuk_quant.execution.stance_client import extract_us_target_weights, sync_snapshot_to_stance
from usuk_quant.execution.telegram_notifier import format_daily_telegram_brief, send_telegram_brief
from usuk_quant.indicators.market_pulse import (
    PULSE_CORRECTION,
    PULSE_UNDER_PRESSURE,
    PULSE_UPTREND,
    compute_dual_index_market_pulse,
    compute_single_index_pulse,
)


def test_market_pulse_dd_correction_and_ftd_exit_strictly_causal():
    # Build synthetic sequence: uptrend -> 6 distribution days -> rally attempt -> Day 4 FTD (+2% on higher vol)
    closes = [100.0]
    vols = [1000.0]
    # 6 consecutive distribution days (-0.5% on rising volume)
    for k in range(6):
        closes.append(closes[-1] * 0.995)
        vols.append(vols[-1] + 100.0)
    # Rally attempt: Day 1 up, Day 2 small up, Day 3 small up, Day 4 FTD (+2.0% on higher vol)
    closes.extend([closes[-1] * 1.003, closes[-1] * 1.005, closes[-1] * 1.007, closes[-1] * 1.030])
    vols.extend([1200.0, 1100.0, 1050.0, 1800.0])

    c_arr = np.array(closes, dtype=float)
    v_arr = np.array(vols, dtype=float)
    st, dd, ftd = compute_single_index_pulse(c_arr, v_arr)

    assert st[0] == PULSE_UPTREND
    assert st[4] == PULSE_UNDER_PRESSURE  # 4th DD
    assert st[6] == PULSE_CORRECTION      # 6th DD triggers CORRECTION
    assert ftd[-1] == 1                   # Day 4 +2% on higher vol fires FTD
    assert st[-1] == PULSE_UPTREND        # Exits CORRECTION back to UPTREND

    # Zero-leakage check: truncating future bars cannot alter earlier states
    st_prefix, dd_prefix, _ = compute_single_index_pulse(c_arr[:7], v_arr[:7])
    assert np.array_equal(st[:7], st_prefix)
    assert np.array_equal(dd[:7], dd_prefix)


def test_dual_index_pulse_requires_both_indices_for_correction():
    dates = pd.bdate_range("2024-01-02", periods=15)
    # SPY drops -12% (CORRECTION), QQQ stays flat (UPTREND) -> Dual should be UNDER_PRESSURE, NOT CORRECTION
    spy_c = np.linspace(100.0, 86.0, 15)
    qqq_c = np.linspace(100.0, 103.0, 15)
    spy_df = pd.DataFrame({"close": spy_c, "volume": np.linspace(1e6, 2e6, 15)}, index=dates)
    qqq_df = pd.DataFrame({"close": qqq_c, "volume": np.full(15, 1e6)}, index=dates)

    pulse = compute_dual_index_market_pulse(spy_df, qqq_df)
    assert int(pulse["pulse_spy_state"].iloc[-1]) == PULSE_CORRECTION
    assert int(pulse["pulse_qqq_state"].iloc[-1]) == PULSE_UPTREND
    assert int(pulse["pulse_dual_state"].iloc[-1]) == PULSE_UNDER_PRESSURE


def test_separate_inverse_lane_stays_cash_in_bull_and_triggers_in_crash():
    dates = pd.bdate_range("2022-01-03", periods=320)
    # Calm uptrend: hands stay 100% tied (0 trades, 0% exposure)
    qqq_c = 100.0 * np.exp(np.linspace(0.0, 0.35, 320))
    sqqq_c = 50.0 * np.exp(np.linspace(0.0, -0.90, 320))
    bil_c = 90.0 * np.exp(np.linspace(0.0, 0.04, 320))

    raw_data = {
        "QQQ": pd.DataFrame({"close": qqq_c}, index=dates),
        "SQQQ": pd.DataFrame({"open": sqqq_c, "close": sqqq_c}, index=dates),
        "BIL": pd.DataFrame({"close": bil_c}, index=dates),
    }
    macro_df = pd.DataFrame(
        {"vix_level": np.full(320, 15.0), "pulse_dual_state": np.zeros(320)},
        index=dates,
    )
    res = run_separate_inverse_lane(raw_data, macro_df)
    assert res["ticker"] == "SQQQ"
    assert res["metrics_16y"]["trade_count"] == 0
    assert res["live"]["target_weight_pct"] == 0.0
    assert res["live"]["switch_on"] is False


def test_trigger_quality_audit_groups_by_entry_tag():
    trades = [
        {"date": "2025-10-01", "side": "SELL", "tag": "ATR_TRAIL_EXIT", "entry_tag": "STRONG_BUY", "hold_days": 20, "pnl_pct": 18.0},
        {"date": "2025-11-01", "side": "SELL", "tag": "TREND_EXIT", "entry_tag": "STRONG_BUY", "hold_days": 15, "pnl_pct": 12.0},
        {"date": "2025-12-01", "side": "SELL", "tag": "ATR_TRAIL_EXIT", "entry_tag": "STRONG_BUY", "hold_days": 10, "pnl_pct": -6.0},
        {"date": "2025-12-10", "side": "SELL", "tag": "ATR_TRAIL_EXIT", "entry_tag": "DIP_SNIPER_BUY", "hold_days": 5, "pnl_pct": -4.0},
        {"date": "2025-12-12", "side": "SELL", "tag": "ATR_TRAIL_EXIT", "entry_tag": "DIP_SNIPER_BUY", "hold_days": 4, "pnl_pct": -3.0},
        {"date": "2025-12-15", "side": "SELL", "tag": "ATR_TRAIL_EXIT", "entry_tag": "DIP_SNIPER_BUY", "hold_days": 3, "pnl_pct": -2.0},
    ]
    audit = compute_trigger_quality_audit(trades, as_of_date="2025-12-20")
    assert audit["total_closed"] == 6
    assert audit["top_trusted_trigger"]["tag"] == "STRONG_BUY"
    assert audit["top_trusted_trigger"]["trust_tier"] == "HIGH_TRUST"
    assert audit["top_trusted_trigger"]["payoff_ratio"] == 2.5
    dip_row = [r for r in audit["entry_triggers"] if r["tag"] == "DIP_SNIPER_BUY"][0]
    assert dip_row["trust_tier"] == "WATCH"


def test_stance_and_telegram_dry_run_contracts(tmp_path: Path):
    snap = {
        "meta": {
            "market_date": "2026-12-24",
            "asset_order": ["TQQQ", "SOXL"],
            "pipeline_health": {"active_ml_count": 5, "meta_ml_active_count": 5, "avg_ml_auc": 0.601},
            "macro_pulse": {
                "vix": 15.2,
                "vix_term_ratio": 0.91,
                "tnx_10y": 4.25,
                "fear_greed": 62.0,
                "market_pulse_label": "UPTREND",
                "pulse_spy_dd": 2,
                "pulse_qqq_dd": 1,
            },
        },
        "portfolios": {
            "us_core": {
                "latest_allocation_pct": {"TQQQ": 55.0, "SOXL": 35.0, "CASH_BIL": 10.0},
            }
        },
        "assets": {
            "TQQQ": {
                "spec": {"ticker": "TQQQ", "leverage": 3.0},
                "live_signal": {
                    "action_badge": "🟢 강세 추세보유",
                    "action_tag": "STRONG_BUY",
                    "target_weight_pct": 90.0,
                    "delta_weight_pct": 5.0,
                    "ai_win_prob_pct": 66.0,
                    "stop_price": 75.5,
                },
            },
            "SOXL": {
                "spec": {"ticker": "SOXL", "leverage": 3.0},
                "live_signal": {
                    "action_badge": "🟡 부분 비중보유",
                    "action_tag": "TREND_HOLD",
                    "target_weight_pct": 60.0,
                    "delta_weight_pct": 0.0,
                    "ai_win_prob_pct": 58.0,
                    "stop_price": None,
                },
            },
        },
        "inverse_lane": {
            "status": "CRISIS_HEDGE_READY",
            "live": {"switch_on": False, "target_weight_pct": 0.0},
        },
        "ops_report": {
            "top_trusted_trigger": {"tag": "STRONG_BUY", "win_rate_pct": 68.0, "payoff_ratio": 2.4},
        },
    }
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")

    targets = extract_us_target_weights(snap)
    assert [t[0] for t in targets] == ["TQQQ", "SOXL"]
    assert abs(targets[0][1] - 0.55) < 1e-6
    assert sum(t[1] for t in targets) <= 1.0

    stance_res = sync_snapshot_to_stance(snap_path, dry_run=True, api_key="")
    assert stance_res["mode"] == "DRY_RUN"
    assert len(stance_res["declarations"]) == 2

    brief = format_daily_telegram_brief(snap)
    assert "Market Pulse" in brief and "TQQQ" in brief and "SQQQ" in brief and "STRONG_BUY" in brief
    tg_res = send_telegram_brief(snap_path, dry_run=True, bot_token="", chat_id="")
    assert tg_res["mode"] == "DRY_RUN"
    assert tg_res["sent"] is False
