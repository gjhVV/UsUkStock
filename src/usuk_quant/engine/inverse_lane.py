"""Separate Crisis-Only Inverse Hedge Lane (SQQQ) — Strictly Isolated from Core Long Ledger.

Empirical findings (16-year 2010–2026 & OOS ablation):
- Always-on inverse switching destroys capital via 3x daily volatility drag & positive equity drift.
- Keeping hands tied by default (~98% idle in BIL cash) and entering ONLY on a confirmed
  Failed Rally breakdown during a Dual-Index Market Pulse CORRECTION (VIX >= 22, QQQ < SMA50,
  QQQ breaking back below SMA10 after a relief bounce) combined with a 3-day No-Progress Exit
  achieves positive 16y & OOS CAGR, Payoff Ratio ~4.9x, and strong 2020 (+43.7%) / 2022 (+27.7%)
  crisis protection.

Zero-leakage guarantee:
- Weight `w[t]` uses strictly close <= `t`, filled at the open of `t+1` with 10bp one-way cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from usuk_quant.engine.backtester import compute_performance_metrics, next_open_returns, split_session_returns
from usuk_quant.indicators.market_pulse import PULSE_CORRECTION, PULSE_LABELS


@dataclass(frozen=True)
class InverseLaneConfig:
    ticker: str = "SQQQ"
    vix_min: float = 22.0
    stop_loss_pct: float = -10.0
    take_profit_pct: float = 28.0
    no_progress_days: int = 3
    max_hold_days: int = 15
    cooldown_days: int = 3
    one_way_cost_bps: float = 10.0


def run_separate_inverse_lane(
    raw_data: Dict[str, pd.DataFrame],
    macro_df: pd.DataFrame,
    cfg: InverseLaneConfig = InverseLaneConfig(),
) -> Dict[str, Any]:
    """Run strictly causal Separate Inverse Hedge Lane (SQQQ) backtest & live state."""
    if cfg.ticker not in raw_data or "QQQ" not in raw_data or "BIL" not in raw_data:
        return {
            "ticker": cfg.ticker,
            "status": "UNAVAILABLE",
            "reason": f"{cfg.ticker}/QQQ/BIL 데이터 부족",
        }

    inv_df = raw_data[cfg.ticker].sort_index()
    qqq_df = raw_data["QQQ"].sort_index()
    bil_df = raw_data["BIL"].sort_index()

    idx = inv_df.index.intersection(qqq_df.index).intersection(macro_df.index)
    if len(idx) < 260:
        return {
            "ticker": cfg.ticker,
            "status": "UNAVAILABLE",
            "reason": "히스토리 부족",
        }

    sq_c = inv_df["close"].reindex(idx).to_numpy(dtype=float)
    sq_o = inv_df["open"].reindex(idx).to_numpy(dtype=float)
    sq_ret = np.concatenate(([0.0], np.diff(sq_c) / np.maximum(1e-9, sq_c[:-1])))
    # Signal of day i fills at open i+1 (the last bar has no next open yet: close is a placeholder)
    fills = np.append(sq_o[1:], sq_c[-1])

    q_c = qqq_df["close"].reindex(idx)
    q_arr = q_c.to_numpy(dtype=float)
    q_sma10 = q_c.rolling(10, min_periods=5).mean().to_numpy(dtype=float)
    q_sma20 = q_c.rolling(20, min_periods=5).mean().to_numpy(dtype=float)
    q_sma50 = q_c.rolling(50, min_periods=10).mean().to_numpy(dtype=float)

    bil_c = bil_df["close"].reindex(idx).ffill().bfill().to_numpy(dtype=float)
    c_ret = np.concatenate(([0.0], np.diff(bil_c) / np.maximum(1e-9, bil_c[:-1])))

    vix = macro_df["vix_level"].reindex(idx).ffill().bfill().to_numpy(dtype=float)
    p_dual = macro_df["pulse_dual_state"].reindex(idx).ffill().fillna(0.0).to_numpy(dtype=float)

    n = len(idx)
    warmup = min(210, max(60, n // 10))
    oos_start = int(warmup + (n - warmup) * 0.70)
    cost_rate = cfg.one_way_cost_bps / 10000.0

    w = np.zeros(n, dtype=float)
    in_pos = False
    hold_days = 0
    cooldown = 0
    entry_date = ""
    entry_price = 0.0
    trades: List[Dict[str, Any]] = []

    for i in range(warmup, n):
        # Strictly causal entry condition on day i close (executed on i+1)
        crash_switch = bool(
            p_dual[i] >= PULSE_CORRECTION
            and vix[i] >= cfg.vix_min
            and q_arr[i] < q_sma50[i]
        )
        failed_rally_break = bool(
            i > 0
            and q_arr[i - 1] >= q_sma10[i - 1]
            and q_arr[i] < q_sma10[i]
        )

        if in_pos:
            hold_days += 1
            pnl_pct = (sq_c[i] / max(1e-9, entry_price) - 1.0) * 100.0

            exit_reason = ""
            if pnl_pct <= cfg.stop_loss_pct:
                exit_reason = f"손절 ({pnl_pct:+.1f}%)"
            elif pnl_pct >= cfg.take_profit_pct:
                exit_reason = f"목표익절 ({pnl_pct:+.1f}%)"
            elif hold_days >= cfg.no_progress_days and pnl_pct < 0.0:
                exit_reason = f"{cfg.no_progress_days}일 무진전 청산 ({pnl_pct:+.1f}%)"
            elif hold_days >= cfg.max_hold_days:
                exit_reason = f"최대보유({cfg.max_hold_days}일) 만료"
            elif q_arr[i] >= q_sma20[i]:
                exit_reason = "QQQ 20일선 회복·스위치 OFF"

            if exit_reason:
                fill_pnl_pct = (fills[i] / max(1e-9, entry_price) - 1.0) * 100.0
                net_pnl = round(fill_pnl_pct - 2.0 * cost_rate * 100.0, 2)
                trades.append(
                    {
                        "entry_date": entry_date,
                        "exit_date": idx[i].strftime("%Y-%m-%d"),
                        "entry_price": round(entry_price, 2),
                        "exit_price": round(float(fills[i]), 2),
                        "hold_days": hold_days,
                        "pnl_pct": net_pnl,
                        "exit_reason": exit_reason,
                    }
                )
                in_pos = False
                cooldown = cfg.cooldown_days
                w[i] = 0.0
            else:
                w[i] = 1.0
        else:
            if cooldown > 0:
                cooldown -= 1
            elif crash_switch and failed_rally_break:
                in_pos = True
                hold_days = 0
                entry_date = idx[i].strftime("%Y-%m-%d")
                entry_price = float(fills[i])
                w[i] = 1.0

    # Strict T+1 execution at the next open
    overnight, intraday = split_session_returns(sq_o, sq_c)
    strat_ret, exec_w = next_open_returns(w, overnight, intraday, c_ret, cost_rate)
    pure_ret, _ = next_open_returns(w, overnight, intraday, 0.0, cost_rate)
    strat_ret = np.clip(strat_ret, -0.99, 5.0)
    pure_ret = np.clip(pure_ret, -0.99, 5.0)
    strat_ret[warmup] = 0.0
    pure_ret[warmup] = 0.0

    m_full = compute_performance_metrics(
        strat_ret[warmup:], sq_ret[warmup:], exec_w[warmup:], cost_rate, pure_cash_rets=pure_ret[warmup:]
    )
    m_oos = compute_performance_metrics(
        strat_ret[oos_start:], sq_ret[oos_start:], exec_w[oos_start:], cost_rate, pure_cash_rets=pure_ret[oos_start:]
    )

    wins = [t["pnl_pct"] for t in trades if t["pnl_pct"] > 0]
    losses = [t["pnl_pct"] for t in trades if t["pnl_pct"] <= 0]
    wr = (len(wins) / len(trades) * 100.0) if trades else 0.0
    avg_w = float(np.mean(wins)) if wins else 0.0
    avg_l = float(np.mean(losses)) if losses else 0.0
    payoff = (avg_w / abs(avg_l)) if losses and abs(avg_l) > 1e-9 else (5.0 if wins else 0.0)

    def _window_ret(start_s: str, end_s: str) -> float:
        mask = (idx >= pd.Timestamp(start_s)) & (idx <= pd.Timestamp(end_s))
        if int(mask.sum()) < 5:
            return 0.0
        return round((float(np.prod(1.0 + pure_ret[mask])) - 1.0) * 100.0, 1)

    last_i = n - 1
    live_switch = bool(p_dual[last_i] >= PULSE_CORRECTION and vix[last_i] >= cfg.vix_min and q_arr[last_i] < q_sma50[last_i])
    live_w = round(float(w[last_i] * 100.0), 1)
    pulse_lbl = PULSE_LABELS.get(int(p_dual[last_i]), "UPTREND")

    if live_w > 0.0:
        live_reason = f"위기 실패반등 확인(Pulse={pulse_lbl}, VIX={vix[last_i]:.1f}) · SQQQ 단기 헷지 활성"
    elif live_switch:
        live_reason = f"폭락 스위치 ON (Pulse={pulse_lbl}, VIX={vix[last_i]:.1f}) · QQQ 10일선 재이탈 대기"
    else:
        live_reason = f"평소 손 묶기 (Pulse={pulse_lbl}, VIX={vix[last_i]:.1f}) · 100% BIL 현금 대기"

    status = "CRISIS_HEDGE_READY" if (m_full["pure_cash_cagr_pct"] > 0 and m_oos["pure_cash_cagr_pct"] > 0 and payoff >= 2.0) else "OBSERVE_ONLY"

    return {
        "ticker": cfg.ticker,
        "status": status,
        "rule_summary": (
            f"Dual Pulse CORRECTION + VIX≥{cfg.vix_min:.0f} + QQQ<SMA50 + 10일선 실패반등 재이탈 진입 | "
            f"{cfg.no_progress_days}일 무진전 청산 · 손절 {cfg.stop_loss_pct:.0f}% · 익절 +{cfg.take_profit_pct:.0f}% · 최대 {cfg.max_hold_days}일"
        ),
        "recommended_sleeve_pct": 10.0,
        "sample_note": f"16년 총 {len(trades)}회 극단 위기 전용 체결 (노출 {m_full['exposure_pct']:.1f}%) — 코어 정배율 계좌와 분리 운용",
        "live": {
            "date": idx[last_i].strftime("%Y-%m-%d"),
            "close": round(float(sq_c[last_i]), 2),
            "switch_on": live_switch,
            "target_weight_pct": live_w,
            "pulse_state": pulse_lbl,
            "vix": round(float(vix[last_i]), 2),
            "qqq_below_sma50": bool(q_arr[last_i] < q_sma50[last_i]),
            "reason": live_reason,
        },
        "metrics_16y": {
            "start_date": idx[warmup].strftime("%Y-%m-%d"),
            "end_date": idx[last_i].strftime("%Y-%m-%d"),
            "bil_cagr_pct": m_full["cagr_pct"],
            "pure_cash_cagr_pct": m_full["pure_cash_cagr_pct"],
            "mdd_pct": m_full["mdd_pct"],
            "exposure_pct": m_full["exposure_pct"],
            "trade_count": len(trades),
            "win_rate_pct": round(wr, 1),
            "payoff_ratio": round(payoff, 2),
            "avg_win_pct": round(avg_w, 2),
            "avg_loss_pct": round(avg_l, 2),
        },
        "metrics_oos": {
            "start_date": idx[oos_start].strftime("%Y-%m-%d"),
            "bil_cagr_pct": m_oos["cagr_pct"],
            "pure_cash_cagr_pct": m_oos["pure_cash_cagr_pct"],
            "mdd_pct": m_oos["mdd_pct"],
        },
        "crisis_returns": {
            "covid_2020_pct": _window_ret("2020-02-15", "2020-05-15"),
            "bear_2022_pct": _window_ret("2022-01-01", "2022-12-31"),
        },
        "recent_trades": trades[-15:][::-1],
    }
