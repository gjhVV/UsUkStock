"""Cross-Market US & UK Multi-Asset Portfolio Allocator.

Builds three institutional portfolios on top of the individually evolved AI signals:
1. US Core 3x Portfolio (TQQQ + SOXL)
2. UK Turbo 3x-5x Portfolio (QQQ5.L + SOXL.L + SMH3.L)
3. Master US+UK AI Rotation Portfolio (all 5 ETFs, volatility-parity + momentum tilted)

When Risk-Off hits across markets, unallocated capital automatically parks in BIL (T-Bills).
All weights are strictly causal (signal at close T, filled at open T+1) with realistic per-market transaction costs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from usuk_quant.config import AssetSpec
from usuk_quant.engine.backtester import BacktestResult, compute_performance_metrics, split_session_returns


def build_multi_asset_portfolio(
    name: str,
    description: str,
    asset_specs: Sequence[AssetSpec],
    results_by_key: Dict[str, BacktestResult],
    features_by_key: Dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    start_date: str | None = None,
    gold_df: pd.DataFrame | None = None,
    core_equity_cap: float = 1.0,
) -> Dict[str, Any]:
    """Combine individual asset AI weights via inverse-leverage risk-parity + momentum tilt.

    When `gold_df` (GLD) is provided (All-Weather Macro Diversifier, H-2026-09):
    - Core leveraged equity allocation is capped at `core_equity_cap` (e.g., 0.75).
    - Remaining capital (permanent diversifier sleeve + Risk-Off idle cash) dynamically
      allocates into GLD when strictly causal Gold Trend holds (close > SMA100 & ROC20 > 0),
      otherwise safely parks in BIL T-Bills (10bp cost on GLD turnover, strict T+1).
    """
    indices = [results_by_key[a.key].equity_curve.index for a in asset_specs if a.key in results_by_key]
    if not indices:
        return {}

    common_start = max(idx[0] for idx in indices)
    if start_date:
        common_start = max(common_start, pd.Timestamp(start_date))
    common_end = min(idx[-1] for idx in indices)

    all_dates = sorted(set().union(*(idx[(idx >= common_start) & (idx <= common_end)] for idx in indices)))
    dt_index = pd.DatetimeIndex(all_dates)
    n = len(dt_index)
    if n < 20:
        return {}

    k = len(asset_specs)
    a_rets = np.zeros((n, k), dtype=float)
    overnight = np.zeros((n, k), dtype=float)
    intraday = np.zeros((n, k), dtype=float)
    is_open = np.zeros((n, k), dtype=bool)
    raw_weights = np.zeros((n, k), dtype=float)
    mom_scores = np.zeros((n, k), dtype=float)
    inv_lev = np.array([1.0 / max(1.0, a.leverage) for a in asset_specs], dtype=float)
    cost_rates = np.array([a.one_way_cost_bps / 10000.0 for a in asset_specs], dtype=float)

    for j, asset in enumerate(asset_specs):
        res = results_by_key[asset.key]
        feat = features_by_key[asset.key]
        c_ser = feat["a_close"].reindex(dt_index).ffill().bfill()
        r_ser = c_ser.pct_change().fillna(0.0).clip(-0.95, 3.0)
        w_ser = pd.Series(res.weights, index=res.equity_curve.index).reindex(dt_index).ffill().fillna(0.0)
        m_ser = feat["u_roc20_pct"].reindex(dt_index).ffill().fillna(0.0)

        # On this market's holidays the price is frozen at the last close (zero session returns)
        o_ser = feat["a_open"].reindex(dt_index).fillna(c_ser)
        overnight[:, j], intraday[:, j] = split_session_returns(
            o_ser.to_numpy(dtype=float), c_ser.to_numpy(dtype=float)
        )
        is_open[:, j] = dt_index.isin(feat.index)
        a_rets[:, j] = r_ser.to_numpy(dtype=float)
        raw_weights[:, j] = w_ser.to_numpy(dtype=float)
        mom_scores[:, j] = m_ser.to_numpy(dtype=float)

    cash_c = cash_df["close"].reindex(dt_index).ffill().bfill()
    cash_r = cash_c.pct_change().fillna(0.0).clip(-0.01, 0.01).to_numpy(dtype=float)

    cap = float(np.clip(core_equity_cap, 0.25, 1.0))
    port_w = np.zeros((n, k), dtype=float)
    for i in range(n):
        active = raw_weights[i]
        if np.sum(active) <= 1e-6:
            continue
        mom_tilt = 1.0 + np.clip(mom_scores[i] / 25.0, -0.35, 0.45)
        pref = inv_lev * mom_tilt
        pref = pref / max(1e-9, float(np.sum(pref)))
        desired = pref * active
        total_w = float(np.sum(desired))
        max_allowed = float(np.max(active))
        if total_w > 1e-6 and total_w < max_allowed:
            scale = min(1.0 / total_w, max_allowed / total_w)
            desired = desired * scale
        if np.sum(desired) > 1.0:
            desired = desired / np.sum(desired)
        port_w[i] = desired * cap

    # Optional Uncorrelated Gold-Trend Macro Diversifier (GLD > SMA100 & ROC20 > 0 -> GLD, else BIL)
    use_gold = gold_df is not None and not gold_df.empty
    gold_w = np.zeros(n, dtype=float)
    gold_on = np.zeros(n, dtype=float)
    gold_id = np.zeros(n, dtype=float)
    if use_gold:
        g_c = gold_df["close"].sort_index().reindex(dt_index).ffill().bfill()
        g_o = gold_df["open"].sort_index().reindex(dt_index).fillna(g_c)
        gold_on, gold_id = split_session_returns(g_o.to_numpy(dtype=float), g_c.to_numpy(dtype=float))
        g_sma100 = g_c.rolling(100, min_periods=20).mean()
        g_roc20 = g_c.pct_change(20).fillna(0.0)
        g_up = ((g_c > g_sma100) & (g_roc20 > 0.0)).to_numpy(dtype=bool)
        idle_target = np.clip(1.0 - np.sum(port_w, axis=1), 0.0, 1.0)
        gold_w = np.where(g_up, idle_target, 0.0)

    # Strict T+1 execution: fill at the next open; orders wait while that asset's own market is closed
    exec_w = np.vstack([np.zeros((1, k)), port_w[:-1]])
    exec_w = pd.DataFrame(exec_w).where(is_open).ffill().fillna(0.0).to_numpy()
    prev_exec_w = np.vstack([np.zeros((1, k)), exec_w[:-1]])
    dw = np.abs(exec_w - prev_exec_w)
    daily_cost = np.sum(dw * cost_rates[None, :], axis=1)

    exec_gold_w = np.concatenate(([0.0], gold_w[:-1]))
    prev_gold_w = np.concatenate(([0.0], exec_gold_w[:-1]))
    gold_cost = np.abs(exec_gold_w - prev_gold_w) * 0.001

    total_invested = np.sum(exec_w, axis=1) + exec_gold_w
    overnight_ret = np.sum(prev_exec_w * overnight, axis=1) + prev_gold_w * gold_on
    intraday_ret = np.sum(exec_w * intraday, axis=1) + exec_gold_w * gold_id
    pure_cash_ret = (1.0 + overnight_ret) * (1.0 + intraday_ret) - 1.0 - daily_cost - gold_cost
    strat_ret = pure_cash_ret + (1.0 - total_invested) * cash_r
    strat_ret[0] = 0.0
    pure_cash_ret[0] = 0.0

    # Equal-weight Buy & Hold benchmark
    bh_curves = np.cumprod(1.0 + a_rets, axis=0)
    bh_port_eq = np.mean(bh_curves, axis=1)
    bh_port_ret = np.diff(bh_port_eq, prepend=bh_port_eq[0]) / np.maximum(1e-9, np.concatenate(([bh_port_eq[0]], bh_port_eq[:-1])))
    bh_port_ret[0] = 0.0

    avg_cost = float(np.mean(cost_rates))
    metrics = compute_performance_metrics(
        strat_rets=strat_ret,
        bh_rets=bh_port_ret,
        weights=total_invested,
        cost_rate=avg_cost,
        pure_cash_rets=pure_cash_ret,
        trades=[],
    )

    eq = np.cumprod(1.0 + strat_ret)
    bh_eq = np.cumprod(1.0 + bh_port_ret)
    peak = np.maximum.accumulate(eq)
    dd = (eq / np.maximum(1e-9, peak) - 1.0) * 100.0

    step = max(1, n // 380)
    idx_sample = list(range(0, n, step))
    if idx_sample[-1] != n - 1:
        idx_sample.append(n - 1)

    latest_alloc = {
        asset.key: round(float(port_w[-1, j] * 100.0), 1)
        for j, asset in enumerate(asset_specs)
    }
    if use_gold:
        latest_alloc["GLD_GOLD"] = round(float(gold_w[-1] * 100.0), 1)
    latest_alloc["CASH_BIL"] = round(max(0.0, 100.0 - sum(latest_alloc.values())), 1)

    return {
        "name": name,
        "description": description,
        "assets": [a.key for a in asset_specs] + (["GLD_GOLD"] if use_gold else []),
        "start_date": dt_index[0].strftime("%Y-%m-%d"),
        "end_date": dt_index[-1].strftime("%Y-%m-%d"),
        "metrics": metrics,
        "latest_allocation_pct": latest_alloc,
        "series": {
            "dates": [dt_index[i].strftime("%Y-%m-%d") for i in idx_sample],
            "strategy": [round(float(eq[i]), 4) for i in idx_sample],
            "buy_and_hold": [round(float(bh_eq[i]), 4) for i in idx_sample],
            "drawdown": [round(float(dd[i]), 2) for i in idx_sample],
            "exposure": [round(float(total_invested[i] * 100.0), 1) for i in idx_sample],
        },
    }
