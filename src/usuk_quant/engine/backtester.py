"""Strictly zero-leakage T+1 Backtester & Institutional QuantStats Evaluator.

Zero-leakage execution rule:
- Signal weight `w[t]` determined strictly from information <= close of day `t`
  is applied to day `t+1` returns:
      net_ret[t+1] = w[t] * asset_ret[t+1] + (1 - w[t]) * cash_ret[t+1] - |w[t] - w[t-1]| * cost_rate
- Evaluates BOTH T-Bill Cash Parking (`use_cash_yield=True`) and Pure 0% Cash (`use_cash_yield=False`).
- Produces complete round-trip trade ledger, stress-period performance breakdown, and risk-adjusted metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from usuk_quant.config import STRESS_PERIODS, AssetSpec
from usuk_quant.engine.genome import StrategyGenome, generate_artistic_weights


@dataclass
class BacktestResult:
    metrics: Dict[str, Any]
    equity_curve: pd.Series
    bh_curve: pd.Series
    underlying_curve: pd.Series
    pure_cash_curve: pd.Series
    drawdown_curve: pd.Series
    bh_drawdown_curve: pd.Series
    weights: np.ndarray
    action_tags: List[str]
    reasons: List[str]
    stop_prices: np.ndarray
    trades: List[Dict[str, Any]]
    stress_breakdown: List[Dict[str, Any]]


def compute_performance_metrics(
    strat_rets: np.ndarray,
    bh_rets: np.ndarray,
    weights: np.ndarray,
    cost_rate: float,
    pure_cash_rets: Optional[np.ndarray] = None,
    trades: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute institutional QuantStats metrics comparing Strategy vs Buy & Hold."""
    n = len(strat_rets)
    if n < 5:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "bh_total_return_pct": 0.0,
            "bh_cagr_pct": 0.0,
            "alpha_cagr_pct": 0.0,
            "pure_cash_total_return_pct": 0.0,
            "pure_cash_cagr_pct": 0.0,
            "mdd_pct": 0.0,
            "bh_mdd_pct": 0.0,
            "mdd_reduction_pct": 0.0,
            "sharpe": 0.0,
            "bh_sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "bh_calmar": 0.0,
            "exposure_pct": 0.0,
            "annual_turnover": 0.0,
            "total_cost_drag_pct": 0.0,
            "trade_count": 0,
            "trades_per_year": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
        }

    years = max(n / 252.0, 1.0 / 252.0)

    def _stats(r: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        eq = np.cumprod(1.0 + r)
        tot = (float(eq[-1]) - 1.0) * 100.0
        cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0 if eq[-1] > 1e-9 else -99.9
        peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        dd = (eq / np.maximum(1e-9, peak) - 1.0) * 100.0
        mdd = float(np.min(dd))
        std = float(np.std(r, ddof=1))
        sharpe = (float(np.mean(r)) / std) * math.sqrt(252.0) if std > 1e-12 else 0.0
        down = r[r < 0.0]
        down_std = float(np.sqrt(np.mean(down * down))) if len(down) > 0 else 0.0
        sortino = (float(np.mean(r)) / down_std) * math.sqrt(252.0) if down_std > 1e-12 else 0.0
        calmar = (cagr / abs(mdd)) if abs(mdd) > 0.5 else (cagr / 0.5)
        return tot, cagr, mdd, sharpe, sortino, calmar

    s_tot, s_cagr, s_mdd, s_sharpe, s_sortino, s_calmar = _stats(strat_rets)
    b_tot, b_cagr, b_mdd, b_sharpe, _, b_calmar = _stats(bh_rets)

    if pure_cash_rets is not None and len(pure_cash_rets) == n:
        p_tot, p_cagr, _, _, _, _ = _stats(pure_cash_rets)
    else:
        p_tot, p_cagr = s_tot, s_cagr

    dw = np.abs(np.diff(weights, prepend=0.0))
    ann_turnover = float(np.sum(dw) / years)
    total_cost_pct = float(np.sum(dw) * cost_rate * 100.0)
    exposure_pct = float(np.mean(weights) * 100.0)

    # Trade-level win rate & profit factor from closed/completed rounds
    closed = [t for t in (trades or []) if t.get("pnl_pct") is not None]
    wins = [float(t["pnl_pct"]) for t in closed if float(t["pnl_pct"]) > 0]
    losses = [float(t["pnl_pct"]) for t in closed if float(t["pnl_pct"]) <= 0]
    win_rate = (len(wins) / len(closed) * 100.0) if closed else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (10.0 if gross_win > 0 else 0.0)

    return {
        "days": int(n),
        "years": round(years, 2),
        "total_return_pct": round(s_tot, 2),
        "cagr_pct": round(s_cagr, 2),
        "bh_total_return_pct": round(b_tot, 2),
        "bh_cagr_pct": round(b_cagr, 2),
        "alpha_cagr_pct": round(s_cagr - b_cagr, 2),
        "pure_cash_total_return_pct": round(p_tot, 2),
        "pure_cash_cagr_pct": round(p_cagr, 2),
        "mdd_pct": round(s_mdd, 2),
        "bh_mdd_pct": round(b_mdd, 2),
        "mdd_reduction_pct": round(abs(b_mdd) - abs(s_mdd), 2),
        "sharpe": round(s_sharpe, 3),
        "bh_sharpe": round(b_sharpe, 3),
        "sortino": round(s_sortino, 3),
        "calmar": round(s_calmar, 3),
        "bh_calmar": round(b_calmar, 3),
        "exposure_pct": round(exposure_pct, 1),
        "annual_turnover": round(ann_turnover, 2),
        "total_cost_drag_pct": round(total_cost_pct, 2),
        "trade_count": len(trades or []),
        "closed_rounds": len(closed),
        "trades_per_year": round(len(trades or []) / years, 1),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(min(pf, 99.0), 2),
        "avg_win_pct": round(float(np.mean(wins)), 2) if wins else 0.0,
        "avg_loss_pct": round(float(np.mean(losses)), 2) if losses else 0.0,
    }


def _extract_trades(
    dates: pd.DatetimeIndex,
    closes: np.ndarray,
    weights: np.ndarray,
    action_tags: List[str],
    reasons: List[str],
    cost_rate: float,
) -> List[Dict[str, Any]]:
    """Extract every artistic buy/trim/exit execution event and compute round-trip PnL."""
    trades: List[Dict[str, Any]] = []
    n = len(dates)
    prev_w = 0.0
    pos_entry_price: Optional[float] = None
    pos_entry_date: Optional[str] = None
    pos_peak_price: float = 0.0

    for i in range(n):
        w = float(weights[i])
        c = float(closes[i])
        dt_str = dates[i].strftime("%Y-%m-%d")
        if prev_w > 0.0 and c > pos_peak_price:
            pos_peak_price = c

        delta = w - prev_w
        if abs(delta) >= 0.05:
            if prev_w == 0.0 and w > 0.0:
                side = "BUY"
                pnl_pct = None
                pos_entry_price = c
                pos_entry_date = dt_str
                pos_peak_price = c
            elif prev_w > 0.0 and w == 0.0:
                side = "SELL"
                if pos_entry_price and pos_entry_price > 0:
                    pnl_pct = round(((c / pos_entry_price) - 1.0 - 2.0 * cost_rate) * 100.0, 2)
                else:
                    pnl_pct = None
                pos_entry_price = None
                pos_entry_date = None
                pos_peak_price = 0.0
            elif delta > 0:
                side = "SCALE_IN"
                pnl_pct = None
                if pos_entry_price is None:
                    pos_entry_price = c
                    pos_entry_date = dt_str
            else:
                side = "PARTIAL_SELL"
                if pos_entry_price and pos_entry_price > 0:
                    pnl_pct = round(((c / pos_entry_price) - 1.0 - 2.0 * cost_rate) * 100.0, 2)
                else:
                    pnl_pct = None

            trades.append(
                {
                    "date": dt_str,
                    "side": side,
                    "tag": action_tags[i],
                    "price": round(c, 4),
                    "prev_weight": round(prev_w * 100.0, 1),
                    "new_weight": round(w * 100.0, 1),
                    "delta_weight": round(delta * 100.0, 1),
                    "pnl_pct": pnl_pct,
                    "entry_date": pos_entry_date,
                    "reason": reasons[i],
                }
            )
            prev_w = w
    return trades


def run_backtest(
    feat: pd.DataFrame,
    asset: AssetSpec,
    genome: StrategyGenome,
    ml_probs: Optional[np.ndarray] = None,
    meta_probs: Optional[np.ndarray] = None,
    start_idx: int = 0,
    end_idx: Optional[int] = None,
    use_cash_yield: bool = True,
    collect_details: bool = True,
) -> BacktestResult:
    """Run strictly zero-leakage T+1 backtest on `feat[start_idx:end_idx]`.

    Note: Indicators and stateful trailing stops are generated across `feat[:end_idx]`
    so warmup history before `start_idx` is properly initialized without lookahead,
    then returns & metrics are strictly evaluated over `[start_idx:end_idx]`.
    """
    full_end = len(feat) if end_idx is None else min(end_idx, len(feat))
    sub_all = feat.iloc[:full_end]
    probs_all = ml_probs[:full_end] if (ml_probs is not None and len(ml_probs) >= full_end) else None
    meta_all = meta_probs[:full_end] if (meta_probs is not None and len(meta_probs) >= full_end) else None

    w_all, tags_all, reasons_all, stops_all = generate_artistic_weights(
        sub_all,
        genome=genome,
        ml_probs=probs_all,
        meta_probs=meta_all,
        leverage=asset.leverage,
    )

    s = max(0, int(start_idx))
    sub = sub_all.iloc[s:full_end]
    w = w_all[s:full_end]
    tags = tags_all[s:full_end]
    reasons = reasons_all[s:full_end]
    stops = stops_all[s:full_end]

    a_ret = sub["a_ret1"].to_numpy(dtype=float)
    c_ret = sub["cash_ret1"].to_numpy(dtype=float)
    u_close = sub["u_close"].to_numpy(dtype=float)
    a_close = sub["a_close"].to_numpy(dtype=float)

    # STRICT T+1 EXECUTION: weight decided at close of day t-1 earns return of day t!
    exec_w = np.concatenate(([0.0], w[:-1]))
    prev_exec_w = np.concatenate(([0.0], exec_w[:-1]))
    dw = np.abs(exec_w - prev_exec_w)
    cost_rate = asset.one_way_cost_bps / 10000.0
    costs = dw * cost_rate

    cash_component = (1.0 - exec_w) * c_ret if use_cash_yield else 0.0
    strat_ret = exec_w * a_ret + cash_component - costs
    pure_cash_ret = exec_w * a_ret - costs

    # Floor daily return at -0.99 to prevent negative equity numerical artifacts
    strat_ret = np.clip(strat_ret, -0.99, 5.0)
    pure_cash_ret = np.clip(pure_cash_ret, -0.99, 5.0)
    bh_ret = np.clip(a_ret, -0.99, 5.0)
    bh_ret[0] = 0.0  # Align day 0 base to 1.0

    # Zero out day 0 strat return for clean normalized 1.0 starting NAV
    strat_ret[0] = 0.0
    pure_cash_ret[0] = 0.0

    trades = (
        _extract_trades(sub.index, a_close, w, tags, reasons, cost_rate)
        if collect_details
        else []
    )
    metrics = compute_performance_metrics(
        strat_rets=strat_ret,
        bh_rets=bh_ret,
        weights=exec_w,
        cost_rate=cost_rate,
        pure_cash_rets=pure_cash_ret,
        trades=trades,
    )

    eq = pd.Series(np.cumprod(1.0 + strat_ret), index=sub.index, name="strategy")
    bh_eq = pd.Series(np.cumprod(1.0 + bh_ret), index=sub.index, name="buy_and_hold")
    pc_eq = pd.Series(np.cumprod(1.0 + pure_cash_ret), index=sub.index, name="pure_cash")
    u_eq = pd.Series(u_close / max(1e-9, float(u_close[0])), index=sub.index, name="underlying")

    eq_dd = (eq / eq.cummax() - 1.0) * 100.0
    bh_dd = (bh_eq / bh_eq.cummax() - 1.0) * 100.0

    stress_list: List[Dict[str, Any]] = []
    if collect_details:
        for p_start, p_end, p_label in STRESS_PERIODS:
            mask = (sub.index >= pd.Timestamp(p_start)) & (sub.index <= pd.Timestamp(p_end))
            if int(mask.sum()) >= 15:
                sr_seg = strat_ret[mask]
                br_seg = bh_ret[mask]
                s_eq_seg = np.cumprod(1.0 + sr_seg)
                b_eq_seg = np.cumprod(1.0 + br_seg)
                s_mdd_seg = float(np.min((s_eq_seg / np.maximum.accumulate(s_eq_seg) - 1.0) * 100.0))
                b_mdd_seg = float(np.min((b_eq_seg / np.maximum.accumulate(b_eq_seg) - 1.0) * 100.0))
                stress_list.append(
                    {
                        "label": p_label,
                        "start": sub.index[mask][0].strftime("%Y-%m-%d"),
                        "end": sub.index[mask][-1].strftime("%Y-%m-%d"),
                        "days": int(mask.sum()),
                        "strategy_return_pct": round((float(s_eq_seg[-1]) - 1.0) * 100.0, 2),
                        "bh_return_pct": round((float(b_eq_seg[-1]) - 1.0) * 100.0, 2),
                        "alpha_pct": round(((float(s_eq_seg[-1]) - float(b_eq_seg[-1])) * 100.0), 2),
                        "strategy_mdd_pct": round(s_mdd_seg, 2),
                        "bh_mdd_pct": round(b_mdd_seg, 2),
                        "avg_exposure_pct": round(float(np.mean(exec_w[mask]) * 100.0), 1),
                    }
                )

    return BacktestResult(
        metrics=metrics,
        equity_curve=eq,
        bh_curve=bh_eq,
        underlying_curve=u_eq,
        pure_cash_curve=pc_eq,
        drawdown_curve=eq_dd,
        bh_drawdown_curve=bh_dd,
        weights=w,
        action_tags=tags,
        reasons=reasons,
        stop_prices=stops,
        trades=trades,
        stress_breakdown=stress_list,
    )


def fast_eval_score(
    feat: pd.DataFrame,
    asset: AssetSpec,
    genome: StrategyGenome,
    ml_probs: Optional[np.ndarray],
    start_idx: int,
    end_idx: int,
) -> Dict[str, float]:
    """Lightweight evaluation used inside the Genetic Evolver inner loop."""
    res = run_backtest(
        feat=feat,
        asset=asset,
        genome=genome,
        ml_probs=ml_probs,
        start_idx=start_idx,
        end_idx=end_idx,
        use_cash_yield=True,
        collect_details=False,
    )
    m = res.metrics
    # Multi-objective risk-adjusted fitness:
    # Strongly rewards beating Buy&Hold CAGR, high Calmar & Sharpe, low MDD, controlled turnover
    alpha_cagr = float(m["alpha_cagr_pct"])
    cagr = float(m["cagr_pct"])
    calmar = float(m["calmar"])
    sharpe = float(m["sharpe"])
    mdd = abs(float(m["mdd_pct"]))
    turnover = float(m["annual_turnover"])
    exposure = float(m["exposure_pct"])

    # Penalize degenerate "all cash" or "excessive churn" genomes
    exposure_pen = 0.0 if exposure >= 15.0 else (15.0 - exposure) * 0.25
    turnover_pen = max(0.0, turnover - 14.0) * 0.12
    mdd_pen = max(0.0, mdd - 45.0) * 0.08

    fitness = (
        0.050 * cagr
        + 0.045 * alpha_cagr
        + 1.65 * min(calmar, 3.5)
        + 1.15 * min(sharpe, 3.0)
        - exposure_pen
        - turnover_pen
        - mdd_pen
    )
    return {
        "fitness": float(fitness),
        "cagr_pct": cagr,
        "bh_cagr_pct": float(m["bh_cagr_pct"]),
        "alpha_cagr_pct": alpha_cagr,
        "pure_cash_cagr_pct": float(m["pure_cash_cagr_pct"]),
        "mdd_pct": float(m["mdd_pct"]),
        "bh_mdd_pct": float(m["bh_mdd_pct"]),
        "sharpe": sharpe,
        "calmar": calmar,
        "bh_calmar": float(m["bh_calmar"]),
        "exposure_pct": exposure,
        "annual_turnover": turnover,
    }
