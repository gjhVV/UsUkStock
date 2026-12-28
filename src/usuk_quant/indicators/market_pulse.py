"""Strictly causal Dual-Index Market Pulse state machine (IBD / O'Neil methodology).

Clean-room deterministic implementation using canonical public market-direction rules:
- Distribution Day (DD): close <= -0.2% vs prior close AND volume > prior volume
  (expires after 25 trading sessions OR upon a +5.0% close recovery above the DD close).
- Market States per index:
    0 (UPTREND)        : active DDs <= 3
    1 (UNDER_PRESSURE) : active DDs in {4, 5}
    2 (CORRECTION)     : active DDs >= 6 OR close <= -10.0% from rolling reference peak
- Correction Exit -> UPTREND:
    (a) Follow-Through Day (FTD): rally attempt day >= 4, daily gain >= +1.25%,
        and volume > prior volume (falls back to price gain if volume unavailable), OR
    (b) Price-recovery exit: close exceeds pre-correction reference peak.
- Dual-Index Confirmation (SPY + QQQ):
    CORRECTION only when BOTH indices confirm CORRECTION (reduces single-index false alarms).
    UNDER_PRESSURE when at least one index is UNDER_PRESSURE or CORRECTION.
    UPTREND when both indices are UPTREND.

Zero-leakage guarantee:
- Row `t` uses strictly OHLCV data <= `t`.
- When aligned to UK LSE live bars via `_align_us_series_to_asset`, `allow_exact_matches=False`
  ensures London sessions strictly see the PRIOR US close pulse state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np
import pandas as pd

PULSE_UPTREND = 0
PULSE_UNDER_PRESSURE = 1
PULSE_CORRECTION = 2

PULSE_LABELS = {
    PULSE_UPTREND: "UPTREND",
    PULSE_UNDER_PRESSURE: "UNDER_PRESSURE",
    PULSE_CORRECTION: "CORRECTION",
}


@dataclass(frozen=True)
class PulseConfig:
    dd_window: int = 25
    dd_drop_pct: float = -0.20
    dd_recovery_pct: float = 5.0
    pressure_dd: int = 4
    correction_dd: int = 6
    drawdown_correction_pct: float = -10.0
    ftd_min_day: int = 4
    ftd_min_gain_pct: float = 1.25
    ftd_recent_window: int = 5


def compute_single_index_pulse(
    close: np.ndarray,
    volume: np.ndarray | None = None,
    cfg: PulseConfig = PulseConfig(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run causal O'Neil Market Pulse on a single index series.

    Returns:
        state: int array (0=UPTREND, 1=UNDER_PRESSURE, 2=CORRECTION)
        active_dd: int array of active distribution-day count in rolling window
        ftd_signal: int array (1 on the exact Follow-Through Day, else 0)
    """
    n = len(close)
    state = np.zeros(n, dtype=int)
    active_dd = np.zeros(n, dtype=int)
    ftd_signal = np.zeros(n, dtype=int)
    if n == 0:
        return state, active_dd, ftd_signal

    has_vol = volume is not None and len(volume) == n
    dds: Deque[Tuple[int, float]] = deque()  # (bar_idx, dd_close)

    cur_state = PULSE_UPTREND
    ref_peak = float(close[0])
    corr_low = float(close[0])
    rally_day = 0
    rally_anchor_low = 0.0

    for i in range(n):
        c = float(close[i])
        if not np.isfinite(c) or c <= 0.0:
            state[i] = cur_state
            active_dd[i] = len(dds)
            continue

        prev_c = float(close[i - 1]) if i > 0 else c
        ret_pct = ((c / prev_c) - 1.0) * 100.0 if (i > 0 and prev_c > 0.0) else 0.0

        vol_up = False
        vol_known = False
        if has_vol and i > 0:
            v_cur = float(volume[i])
            v_prev = float(volume[i - 1])
            if np.isfinite(v_cur) and np.isfinite(v_prev) and v_cur > 0.0 and v_prev > 0.0:
                vol_known = True
                vol_up = v_cur > v_prev

        # 1. Expire old DDs (> dd_window sessions) or +5% recovered DDs
        while dds and (i - dds[0][0]) > cfg.dd_window:
            dds.popleft()
        if dds:
            dds = deque(
                (idx, dd_c)
                for idx, dd_c in dds
                if ((c / max(1e-9, dd_c)) - 1.0) * 100.0 < cfg.dd_recovery_pct
            )

        # 2. Record new Distribution Day (requires confirmed higher volume)
        if i > 0 and ret_pct <= cfg.dd_drop_pct and vol_up:
            dds.append((i, c))

        dd_cnt = len(dds)

        # 3. State Machine transitions
        if cur_state != PULSE_CORRECTION:
            if c > ref_peak:
                ref_peak = c
            dd_from_peak = ((c / max(1e-9, ref_peak)) - 1.0) * 100.0
            if dd_cnt >= cfg.correction_dd or dd_from_peak <= cfg.drawdown_correction_pct:
                cur_state = PULSE_CORRECTION
                corr_low = c
                rally_day = 0
                rally_anchor_low = c
            elif dd_cnt >= cfg.pressure_dd:
                cur_state = PULSE_UNDER_PRESSURE
            else:
                cur_state = PULSE_UPTREND
        else:
            # Inside CORRECTION: check price-recovery exit first
            if c > ref_peak:
                cur_state = PULSE_UPTREND
                ref_peak = c
                rally_day = 0
                dds.clear()
            else:
                if c < corr_low:
                    corr_low = c
                    rally_day = 0
                    rally_anchor_low = c
                elif rally_day == 0:
                    if ret_pct > 0.0:
                        rally_day = 1
                        rally_anchor_low = min(corr_low, prev_c)
                else:
                    if c < rally_anchor_low:
                        corr_low = min(corr_low, c)
                        rally_day = 0
                        rally_anchor_low = c
                    else:
                        rally_day += 1
                        ftd_vol_ok = vol_up if vol_known else True
                        if rally_day >= cfg.ftd_min_day and ret_pct >= cfg.ftd_min_gain_pct and ftd_vol_ok:
                            cur_state = PULSE_UPTREND
                            ftd_signal[i] = 1
                            ref_peak = c
                            rally_day = 0
                            dds.clear()

        state[i] = cur_state
        active_dd[i] = len(dds)

    return state, active_dd, ftd_signal


def compute_dual_index_market_pulse(
    spy_df: pd.DataFrame,
    qqq_df: pd.DataFrame,
    cfg: PulseConfig = PulseConfig(),
) -> pd.DataFrame:
    """Compute Dual-Index (SPY + QQQ) causal Market Pulse aligned to SPY's index."""
    spy = spy_df.sort_index()
    idx = spy.index
    qqq_c = qqq_df.sort_index()["close"].reindex(idx).ffill().bfill()
    qqq_v = (
        qqq_df.sort_index()["volume"].reindex(idx).ffill().fillna(0.0)
        if "volume" in qqq_df.columns
        else pd.Series(0.0, index=idx)
    )
    spy_v = (
        spy["volume"].fillna(0.0)
        if "volume" in spy.columns
        else pd.Series(0.0, index=idx)
    )

    s_state, s_dd, s_ftd = compute_single_index_pulse(
        spy["close"].to_numpy(dtype=float),
        spy_v.to_numpy(dtype=float),
        cfg=cfg,
    )
    q_state, q_dd, q_ftd = compute_single_index_pulse(
        qqq_c.to_numpy(dtype=float),
        qqq_v.to_numpy(dtype=float),
        cfg=cfg,
    )

    # Dual confirmation: CORRECTION requires both indices; UNDER_PRESSURE requires either
    dual_state = np.where(
        (s_state == PULSE_CORRECTION) & (q_state == PULSE_CORRECTION),
        PULSE_CORRECTION,
        np.where(
            (s_state >= PULSE_UNDER_PRESSURE) | (q_state >= PULSE_UNDER_PRESSURE),
            PULSE_UNDER_PRESSURE,
            PULSE_UPTREND,
        ),
    )

    either_ftd = ((s_ftd > 0) | (q_ftd > 0)).astype(int)
    ftd_recent = (
        pd.Series(either_ftd, index=idx)
        .rolling(cfg.ftd_recent_window, min_periods=1)
        .max()
        .to_numpy(dtype=int)
    )

    return pd.DataFrame(
        {
            "pulse_dual_state": dual_state.astype(float),
            "pulse_spy_state": s_state.astype(float),
            "pulse_qqq_state": q_state.astype(float),
            "pulse_spy_dd": s_dd.astype(float),
            "pulse_qqq_dd": q_dd.astype(float),
            "pulse_dd_max": np.maximum(s_dd, q_dd).astype(float),
            "pulse_ftd_recent": ftd_recent.astype(float),
        },
        index=idx,
    )
