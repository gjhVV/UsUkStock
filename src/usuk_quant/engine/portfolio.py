"""Cross-Market US & UK Multi-Asset Portfolio Allocator.

Builds three institutional portfolios on top of the individually evolved AI signals:
1. US Core 3x Portfolio (TQQQ + SOXL)
2. UK Turbo 3x-5x Portfolio (QQQ5.L + SOXL.L + SMH3.L)
3. Master US+UK AI Rotation Portfolio (all 5 ETFs, volatility-parity + momentum tilted)

When Risk-Off hits across markets, unallocated capital automatically parks in BIL (T-Bills).
All weights are strictly causal (applied on T+1) with realistic per-market transaction costs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from usuk_quant.config import AssetSpec
from usuk_quant.engine.backtester import BacktestResult, compute_performance_metrics


def build_multi_asset_portfolio(
    name: str,
    description: str,
    asset_specs: Sequence[AssetSpec],
    results_by_key: Dict[str, BacktestResult],
    features_by_key: Dict[str, pd.DataFrame],
    cash_df: pd.DataFrame,
    start_date: str | None = None,
) -> Dict[str, Any]:
    """Combine individual asset AI weights via inverse-leverage risk-parity + momentum tilt."""
    # Common trading calendar (intersection or union aligned on US/LSE dates with ffill for equity)
    indices = [results_by_key[a.key].equity_curve.index for a in asset_specs if a.key in results_by_key]
    if not indices:
        return {}

    common_start = max(idx[0] for idx in indices)
    if start_date:
        common_start = max(common_start, pd.Timestamp(start_date))
    common_end = min(idx[-1] for idx in indices)

    # Use union of dates within [common_start, common_end] so both US and UK holidays are handled cleanly
    all_dates = sorted(set().union(*(idx[(idx >= common_start) & (idx <= common_end)] for idx in indices)))
    dt_index = pd.DatetimeIndex(all_dates)
    n = len(dt_index)
    if n < 20:
        return {}

    k = len(asset_specs)
    a_rets = np.zeros((n, k), dtype=float)
    raw_weights = np.zeros((n, k), dtype=float)
    mom_scores = np.zeros((n, k), dtype=float)
    inv_lev = np.array([1.0 / max(1.0, a.leverage) for a in asset_specs], dtype=float)
    cost_rates = np.array([a.one_way_cost_bps / 10000.0 for a in asset_specs], dtype=float)

    for j, asset in enumerate(asset_specs):
        res = results_by_key[asset.key]
        feat = features_by_key[asset.key]
        # Reindex prices & weights onto common calendar (ffill weights on exchange holiday, 0% return on holiday)
        c_ser = feat["a_close"].reindex(dt_index).ffill().bfill()
        r_ser = c_ser.pct_change().fillna(0.0).clip(-0.95, 3.0)
        w_ser = pd.Series(res.weights, index=res.equity_curve.index).reindex(dt_index).ffill().fillna(0.0)
        m_ser = feat["u_roc20_pct"].reindex(dt_index).ffill().fillna(0.0)

        a_rets[:, j] = r_ser.to_numpy(dtype=float)
        raw_weights[:, j] = w_ser.to_numpy(dtype=float)
        mom_scores[:, j] = m_ser.to_numpy(dtype=float)

    cash_c = cash_df["close"].reindex(dt_index).ffill().bfill()
    cash_r = cash_c.pct_change().fillna(0.0).clip(-0.01, 0.01).to_numpy(dtype=float)

    # Dynamic portfolio allocation:
    # Base share = inverse leverage parity * (1 + bounded momentum tilt) * individual AI signal w_j
    # Total equity exposure capped at 100%, remainder parked in T-Bill (BIL)
    port_w = np.zeros((n, k), dtype=float)
    for i in range(n):
        active = raw_weights[i]
        if np.sum(active) <= 1e-6:
            continue
        # Soft momentum tilt: rewards stronger sector (Nasdaq vs Semi) without all-or-nothing whipsaw
        mom_tilt = 1.0 + np.clip(mom_scores[i] / 25.0, -0.35, 0.45)
        pref = inv_lev * mom_tilt
        pref = pref / max(1e-9, float(np.sum(pref)))
        desired = pref * active
        # Scale up gently when strong conviction exists so average invested exposure stays healthy, capped at 1.0
        total_w = float(np.sum(desired))
        max_allowed = float(np.max(active))  # Never exceed highest individual asset conviction
        if total_w > 1e-6 and total_w < max_allowed:
            scale = min(1.0 / total_w, max_allowed / total_w)
            desired = desired * scale
        if np.sum(desired) > 1.0:
            desired = desired / np.sum(desired)
        port_w[i] = desired

    # Strict T+1 execution
    exec_w = np.vstack([np.zeros((1, k)), port_w[:-1]])
    prev_exec_w = np.vstack([np.zeros((1, k)), exec_w[:-1]])
    dw = np.abs(exec_w - prev_exec_w)
    daily_cost = np.sum(dw * cost_rates[None, :], axis=1)

    total_invested = np.sum(exec_w, axis=1)
    strat_ret = np.sum(exec_w * a_rets, axis=1) + (1.0 - total_invested) * cash_r - daily_cost
    pure_cash_ret = np.sum(exec_w * a_rets, axis=1) - daily_cost
    strat_ret[0] = 0.0
    pure_cash_ret[0] = 0.0

    # Equal-weight Buy & Hold benchmark (rebalanced never — true buy and hold!)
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

    # Downsample chart series if > 420 points to keep dashboard JSON crisp & fast
    step = max(1, n // 380)
    idx_sample = list(range(0, n, step))
    if idx_sample[-1] != n - 1:
        idx_sample.append(n - 1)

    latest_alloc = {
        asset.key: round(float(port_w[-1, j] * 100.0), 1)
        for j, asset in enumerate(asset_specs)
    }
    latest_alloc["CASH_BIL"] = round(max(0.0, 100.0 - sum(latest_alloc.values())), 1)

    return {
        "name": name,
        "description": description,
        "assets": [a.key for a in asset_specs],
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
