"""Simple yardsticks the TQQQ champion has to beat: TQQQ above QQQ's 200-day average, and holding QQQ."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from usuk_quant.engine.backtester import compute_performance_metrics, next_open_returns, split_session_returns


def run_tqqq_benchmarks(feat: pd.DataFrame, start: pd.Timestamp | str, cost_rate: float) -> Dict[str, Dict[str, Any]]:
    """Score both yardsticks over `feat[start:]` with the champion's T+1 open fills, cost and BIL yield."""
    sub = feat.loc[pd.Timestamp(start):]
    overnight, intraday = split_session_returns(sub["a_open"].to_numpy(float), sub["a_close"].to_numpy(float))
    w = (sub["u_dist_sma200_pct"].to_numpy(float) > 0.0).astype(float)
    sma_ret, exec_w = next_open_returns(w, overnight, intraday, sub["cash_ret1"].to_numpy(float), cost_rate)
    sma_ret[0] = 0.0
    qqq_ret = sub["u_close"].pct_change().fillna(0.0).to_numpy(float)

    m = compute_performance_metrics(sma_ret, qqq_ret, exec_w, cost_rate)
    keys = ("total_return_pct", "cagr_pct", "mdd_pct", "sharpe", "calmar")
    return {"sma200": {k: m[k] for k in keys}, "qqq": {k: m[f"bh_{k}"] for k in keys}}
