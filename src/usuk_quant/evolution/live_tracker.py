"""Zero-Backfill Forward-Live Out-of-Time Performance Tracker (Live vs Backtest Audit).

Reads immutable daily signal declarations from `data/signal_ledger.jsonl` and grades each
signal strictly forward from its next-session (T+1) OPEN fill, using exchange prices from Yahoo
Finance minus realistic execution cost (10bp US / 25bp UK LSE) + BIL T-Bill yield when idle.

Tracks official 63-trading-day forward milestone progress (matching Stance's live standard),
live equity curve, hit rate, realized vs expected drift, and Stance/Telegram readiness.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from usuk_quant.config import ASSET_BY_KEY, DATA_DIR, TARGET_ASSETS
from usuk_quant.evolution.ledger import SIGNAL_LEDGER_PATH

STANCE_LEDGER_PATH = DATA_DIR / "stance_ledger.json"
OFFICIAL_LIVE_DAYS_GOAL = 63


def load_signal_ledger_rows(path: Path = SIGNAL_LEDGER_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("date") and obj.get("asset_key"):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def evaluate_forward_live_track_record(
    raw_data: Dict[str, pd.DataFrame],
    ledger_path: Path = SIGNAL_LEDGER_PATH,
    stance_ledger_path: Path = STANCE_LEDGER_PATH,
) -> Dict[str, Any]:
    """Grade recorded live signals strictly forward (T -> T+1) with zero backfill."""
    rows = load_signal_ledger_rows(ledger_path)

    # Deduplicate by (asset_key, date), keeping the earliest recorded declaration for zero-backfill integrity
    by_asset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_signal_dates = set()
    for r in rows:
        ak = str(r["asset_key"])
        dt = str(r["date"])
        if ak not in ASSET_BY_KEY:
            continue
        by_asset.setdefault(ak, {})
        if dt not in by_asset[ak]:
            by_asset[ak][dt] = r
        all_signal_dates.add(dt)

    bil_df = raw_data.get("BIL")
    bil_rets = (
        bil_df["close"].sort_index().pct_change().fillna(0.0).clip(-0.01, 0.01)
        if bil_df is not None and not bil_df.empty
        else pd.Series(dtype=float)
    )

    per_asset_stats: Dict[str, Dict[str, Any]] = {}
    daily_port_returns: Dict[str, List[float]] = {}
    daily_bh_returns: Dict[str, List[float]] = {}
    total_graded_obs = 0
    total_hits = 0

    for asset in TARGET_ASSETS:
        ak = asset.key
        sig_map = by_asset.get(ak, {})
        price_df = raw_data.get(asset.ticker)
        cost_rate = asset.one_way_cost_bps / 10000.0

        if not sig_map or price_df is None or price_df.empty:
            per_asset_stats[ak] = {
                "ticker": asset.ticker,
                "signal_days": len(sig_map),
                "graded_days": 0,
                "cum_return_pct": 0.0,
                "bh_return_pct": 0.0,
                "alpha_pct": 0.0,
                "hit_rate_pct": 0.0,
                "avg_weight_pct": 0.0,
                "latest_signal_date": max(sig_map.keys()) if sig_map else None,
            }
            continue

        px = price_df["close"].sort_index()
        px_open = price_df["open"].sort_index()
        px_dates = list(px.index)
        date_to_pos = {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(px_dates)}

        sorted_dates = sorted(sig_map.keys())
        eq = 1.0
        bh_eq = 1.0
        prev_w = 0.0
        graded = 0
        hits = 0
        weights_seen: List[float] = []

        for dt_s in sorted_dates:
            w = max(0.0, min(1.0, float(sig_map[dt_s].get("target_weight_pct", 0.0)) / 100.0))
            weights_seen.append(w * 100.0)
            pos = date_to_pos.get(dt_s)
            if pos is None or pos + 1 >= len(px_dates):
                prev_w = w
                continue

            next_ts = px_dates[pos + 1]
            next_dt_s = next_ts.strftime("%Y-%m-%d")
            c0 = float(px.iloc[pos])
            o1 = float(px_open.iloc[pos + 1])
            c1 = float(px.iloc[pos + 1])
            if c0 <= 0.0 or o1 <= 0.0 or c1 <= 0.0:
                prev_w = w
                continue

            a_ret = (c1 / c0) - 1.0
            c_ret = float(bil_rets.loc[next_ts]) if next_ts in bil_rets.index else 0.0
            cost = abs(w - prev_w) * cost_rate
            # Previous weight bears the overnight gap; the new weight fills at the open
            day_ret = (c1 / o1) - 1.0
            gross = (1.0 + prev_w * ((o1 / c0) - 1.0)) * (1.0 + w * day_ret) - 1.0
            net_ret = gross + (1.0 - w) * c_ret - cost

            eq *= 1.0 + max(-0.99, net_ret)
            bh_eq *= 1.0 + max(-0.99, a_ret)
            graded += 1
            total_graded_obs += 1
            if (w >= 0.15 and day_ret > 0.0) or (w < 0.15 and day_ret <= 0.0):
                hits += 1
                total_hits += 1

            daily_port_returns.setdefault(next_dt_s, []).append(net_ret)
            daily_bh_returns.setdefault(next_dt_s, []).append(a_ret)
            prev_w = w

        strat_pct = (eq - 1.0) * 100.0
        bh_pct = (bh_eq - 1.0) * 100.0
        per_asset_stats[ak] = {
            "ticker": asset.ticker,
            "signal_days": len(sorted_dates),
            "graded_days": graded,
            "cum_return_pct": round(strat_pct, 2),
            "bh_return_pct": round(bh_pct, 2),
            "alpha_pct": round(strat_pct - bh_pct, 2),
            "hit_rate_pct": round((hits / graded * 100.0), 1) if graded > 0 else 0.0,
            "avg_weight_pct": round(float(np.mean(weights_seen)), 1) if weights_seen else 0.0,
            "latest_signal_date": sorted_dates[-1],
        }

    # Build portfolio forward-live equity curve
    graded_dates = sorted(daily_port_returns.keys())
    p_eq = 1.0
    b_eq = 1.0
    p_peak = 1.0
    p_mdd = 0.0
    curve_dates: List[str] = []
    curve_strat: List[float] = []
    curve_bh: List[float] = []
    for d in graded_dates:
        pr = float(np.mean(daily_port_returns[d]))
        br = float(np.mean(daily_bh_returns[d]))
        p_eq *= 1.0 + max(-0.99, pr)
        b_eq *= 1.0 + max(-0.99, br)
        p_peak = max(p_peak, p_eq)
        p_mdd = min(p_mdd, (p_eq / p_peak - 1.0) * 100.0)
        curve_dates.append(d)
        curve_strat.append(round(p_eq, 4))
        curve_bh.append(round(b_eq, 4))

    unique_days_recorded = len(all_signal_dates)
    graded_days_count = len(graded_dates)
    progress_pct = round(min(100.0, (unique_days_recorded / OFFICIAL_LIVE_DAYS_GOAL) * 100.0), 1)
    first_date = min(all_signal_dates) if all_signal_dates else None
    last_date = max(all_signal_dates) if all_signal_dates else None

    stance_status: Dict[str, Any] = {"mode": "READY", "last_sync": None, "total_declarations": 0}
    if stance_ledger_path.exists():
        try:
            st_data = json.loads(stance_ledger_path.read_text(encoding="utf-8"))
            if isinstance(st_data, dict):
                stance_status = {
                    "mode": st_data.get("mode", "DRY_RUN"),
                    "last_sync": st_data.get("last_sync"),
                    "total_declarations": int(st_data.get("total_declarations", 0)),
                    "last_market_date": st_data.get("last_market_date"),
                }
        except Exception:
            pass

    live_stage = (
        "OFFICIAL_VERIFIED"
        if unique_days_recorded >= OFFICIAL_LIVE_DAYS_GOAL
        else ("ACCUMULATING" if unique_days_recorded > 0 else "INITIALIZING")
    )

    return {
        "stage": live_stage,
        "first_signal_date": first_date,
        "latest_signal_date": last_date,
        "recorded_days": unique_days_recorded,
        "graded_forward_days": graded_days_count,
        "official_goal_days": OFFICIAL_LIVE_DAYS_GOAL,
        "milestone_progress_pct": progress_pct,
        "portfolio_cum_return_pct": round((p_eq - 1.0) * 100.0, 2),
        "portfolio_bh_return_pct": round((b_eq - 1.0) * 100.0, 2),
        "portfolio_alpha_pct": round(((p_eq - 1.0) - (b_eq - 1.0)) * 100.0, 2),
        "portfolio_mdd_pct": round(p_mdd, 2),
        "overall_hit_rate_pct": round((total_hits / total_graded_obs * 100.0), 1) if total_graded_obs > 0 else 0.0,
        "stance_sync": stance_status,
        "per_asset": per_asset_stats,
        "curve": {
            "dates": curve_dates,
            "strategy": curve_strat,
            "buy_and_hold": curve_bh,
        },
    }
