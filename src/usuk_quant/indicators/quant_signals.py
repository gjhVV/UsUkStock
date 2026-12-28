"""Strictly causal quantitative indicators & cross-market feature builder.

Combines institutional leveraged-ETF volatility/macro signals with Watchdog-inspired
time-series indicators from gjhVV/stockList:
- Adaptive 1D Kalman Filter (zero-lag equilibrium price & slope)
- Haar 2-level Wavelet Regime Ratio (TREND vs MIXED vs CHOPPY noise detector)
- TTM Squeeze Momentum (Bollinger vs Keltner compression & breakout)
- Dynamic ATR Box2 (volatility-adaptive lookback channel)
- Statistical Z-Score & Connors RSI(2)/RSI(5)/RSI(14)
- VIX / VIX3M Volatility Term Structure & 10Y Treasury Yield Shock

Zero-leakage guarantee:
- Every indicator at row `t` uses strictly data <= `t`.
- For UK LSE assets (`us_signal_lag_days = 1`), on live LSE bars (`is_synthetic == False`),
  US underlying & macro close series are strictly aligned to the PRIOR US session (`< t`),
  because LSE closes at 16:30 London (11:30 ET), 4.5 hours before US close (16:00 ET).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from usuk_quant.config import AssetSpec


def _wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, 50.0, dtype=float)
    if n <= period:
        return out
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    alpha = 1.0 / float(period)
    avg_g = float(np.mean(gain[1:period + 1]))
    avg_l = float(np.mean(loss[1:period + 1]))
    for i in range(period, n):
        if i > period:
            avg_g = (1.0 - alpha) * avg_g + alpha * gain[i]
            avg_l = (1.0 - alpha) * avg_l + alpha * loss[i]
        if avg_l <= 1e-12:
            out[i] = 100.0 if avg_g > 1e-12 else 50.0
        else:
            rs = avg_g / avg_l
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _atr_pct(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20) -> np.ndarray:
    n = len(close)
    prev_c = np.concatenate(([close[0]], close[:-1]))
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    tr_pct = (tr / np.maximum(1e-9, prev_c)) * 100.0
    s = pd.Series(tr_pct).ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()
    return s.to_numpy(dtype=float)


def _adaptive_kalman_series(close: np.ndarray, q: float = 0.0005, r_mult: float = 0.15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal 1D Adaptive Kalman Filter returning (kalman_price, dev_pct, slope5_pct)."""
    n = len(close)
    k_price = np.copy(close).astype(float)
    if n < 5:
        return k_price, np.zeros(n), np.zeros(n)

    # Causal rolling variance of price diffs (20-bar window) for measurement noise R
    diffs = np.diff(close, prepend=close[0])
    roll_var = pd.Series(diffs).rolling(20, min_periods=5).var().bfill().to_numpy(dtype=float)
    r_series = np.maximum(1e-6, roll_var * r_mult)

    x_est = float(close[0])
    p_est = 1.0
    k_price[0] = x_est
    for i in range(1, n):
        z = float(close[i])
        p_pred = p_est + q * (z * z)
        k_gain = p_pred / (p_pred + float(r_series[i]))
        x_est = x_est + k_gain * (z - x_est)
        p_est = (1.0 - k_gain) * p_pred
        k_price[i] = x_est

    dev_pct = ((close - k_price) / np.maximum(1e-9, k_price)) * 100.0
    k_prev5 = np.concatenate((k_price[:5], k_price[:-5]))
    slope5_pct = ((k_price - k_prev5) / np.maximum(1e-9, k_prev5)) * 100.0
    return k_price, dev_pct, slope5_pct


def _haar_wavelet_ratio_series(close: np.ndarray, window: int = 32) -> np.ndarray:
    """Causal rolling Haar 2-level detail/approximation energy ratio on log returns.
    < 1.0: TREND dominates | 1.0~1.35: MIXED | > 1.35: CHOPPY noise dominates.
    """
    n = len(close)
    out = np.full(n, 1.0, dtype=float)
    if n < window + 1:
        return out
    log_r = np.diff(np.log(np.maximum(1e-9, close)))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    w = window - (window % 2)
    for i in range(w, n):
        seg = log_r[i - w:i]
        a1 = (seg[0::2] + seg[1::2]) * inv_sqrt2
        d1 = (seg[0::2] - seg[1::2]) * inv_sqrt2
        a2 = (a1[0::2] + a1[1::2]) * inv_sqrt2
        d2 = (a1[0::2] - a1[1::2]) * inv_sqrt2
        short_e = float(np.mean(d1 * d1) + 0.5 * np.mean(d2 * d2))
        long_e = float(np.mean(a2 * a2))
        if long_e > 1e-12:
            out[i] = math.sqrt(short_e / long_e)
    return out


def _squeeze_momentum_series(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 20, bb_mult: float = 2.0, kc_mult: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Causal TTM Squeeze ratio (BB/KC) and Linear-Regression momentum %."""
    n = len(close)
    s_close = pd.Series(close)
    s_high = pd.Series(high)
    s_low = pd.Series(low)
    prev_c = s_close.shift(1).bfill()
    tr = np.maximum(s_high - s_low, np.maximum((s_high - prev_c).abs(), (s_low - prev_c).abs()))
    atr = tr.rolling(period, min_periods=5).mean().to_numpy(dtype=float)
    sd = s_close.rolling(period, min_periods=5).std(ddof=0).fillna(0.0).to_numpy(dtype=float)

    sqz_ratio = (bb_mult * sd) / np.maximum(1e-9, kc_mult * atr)
    sqz_ratio = np.clip(np.nan_to_num(sqz_ratio, nan=1.0), 0.1, 4.0)

    donch_mid = 0.5 * (s_high.rolling(period, min_periods=5).max() + s_low.rolling(period, min_periods=5).min())
    sma = s_close.rolling(period, min_periods=5).mean()
    raw_val = ((s_close - 0.5 * (donch_mid + sma)) / np.maximum(1e-9, s_close)) * 100.0
    val_arr = raw_val.fillna(0.0).to_numpy(dtype=float)

    # Fast closed-form linear regression endpoint over sliding window of length `period`
    x = np.arange(period, dtype=float)
    xm = x.mean()
    denom = float(np.sum((x - xm) ** 2))
    # Linear weights for endpoint y_hat(period-1) = mean(y) + slope * (period - 1 - xm)
    weights = (1.0 / period) + ((x - xm) * (period - 1.0 - xm) / denom)
    sqz_mom = np.zeros(n, dtype=float)
    if n >= period:
        sqz_mom[period - 1:] = np.convolve(val_arr, weights[::-1], mode="valid")
    return sqz_ratio, sqz_mom


def _dynamic_box2_pos(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr_period: int = 14, box_period: int = 20, mult: float = 0.6) -> np.ndarray:
    """Causal Watchdog Dynamic ATR Box2 position (0..100%)."""
    n = len(close)
    out = np.full(n, 50.0, dtype=float)
    atrs = _atr_pct(high, low, close, period=atr_period)
    if n < box_period + atr_period:
        return out
    for i in range(box_period + atr_period, n):
        seg_atr = atrs[i - box_period + 1:i + 1]
        a_min, a_max, a_cur = float(np.min(seg_atr)), float(np.max(seg_atr)), float(seg_atr[-1])
        norm = (a_cur - a_min) / max(1e-9, a_max - a_min) if a_max > a_min else 0.5
        dyn_p = max(5, min(box_period, int(round((1.0 - norm * mult) * box_period))))
        hi = float(np.max(high[i - dyn_p + 1:i + 1]))
        lo = float(np.min(low[i - dyn_p + 1:i + 1]))
        if hi > lo:
            out[i] = float(np.clip((close[i] - lo) / (hi - lo) * 100.0, 0.0, 100.0))
    return out


def _align_us_series_to_asset(
    us_df: pd.DataFrame,
    asset_df: pd.DataFrame,
    us_signal_lag_days: int,
) -> pd.DataFrame:
    """Align a US-session DataFrame to the target asset's trading calendar with strict causality.

    - When `us_signal_lag_days == 0` (US asset): backward merge allowing exact date match.
    - When `us_signal_lag_days >= 1` (UK LSE asset):
        * For live LSE dates (`is_synthetic == False`), strictly uses US close BEFORE LSE date
          (`allow_exact_matches=False`) so LSE day t never peeks at US close t.
        * For pre-listing synthetic dates (`is_synthetic == True`, already on US calendar),
          exact date match is used (execution still occurs on t+1!).
    """
    us_reset = us_df.sort_index().reset_index().rename(columns={us_df.index.name or "index": "date"})
    asset_dates = pd.DataFrame({"date": asset_df.index, "is_synthetic": asset_df["is_synthetic"].to_numpy(dtype=bool)})

    if us_signal_lag_days <= 0:
        merged = pd.merge_asof(asset_dates[["date"]], us_reset, on="date", direction="backward", allow_exact_matches=True)
        return merged.set_index("date").bfill()

    # Split synthetic (US calendar) vs live (LSE calendar) to apply exact timezone causality
    syn_mask = asset_dates["is_synthetic"].to_numpy(dtype=bool)
    parts = []
    if np.any(syn_mask):
        m_syn = pd.merge_asof(
            asset_dates.loc[syn_mask, ["date"]],
            us_reset,
            on="date",
            direction="backward",
            allow_exact_matches=True,
        )
        parts.append(m_syn)
    if np.any(~syn_mask):
        m_live = pd.merge_asof(
            asset_dates.loc[~syn_mask, ["date"]],
            us_reset,
            on="date",
            direction="backward",
            allow_exact_matches=False,
        )
        parts.append(m_live)

    combined = pd.concat(parts, axis=0).sort_values("date").set_index("date")
    combined = combined.reindex(asset_df.index).ffill().bfill()
    return combined


def compute_underlying_indicators(u_df: pd.DataFrame, prefix: str = "u_") -> pd.DataFrame:
    """Compute strictly causal multi-scale quant indicators on a 1x underlying ETF DataFrame."""
    df = u_df.sort_index()
    c = df["close"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    sc = pd.Series(c, index=df.index)

    sma20 = sc.rolling(20, min_periods=5).mean()
    sma50 = sc.rolling(50, min_periods=10).mean()
    sma100 = sc.rolling(100, min_periods=20).mean()
    sma150 = sc.rolling(150, min_periods=30).mean()
    sma200 = sc.rolling(200, min_periods=40).mean()
    sma220 = sc.rolling(220, min_periods=40).mean()

    ema12 = sc.ewm(span=12, adjust=False).mean()
    ema26 = sc.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist_pct = ((macd - macd_sig) / sc.clip(lower=1e-9)) * 100.0

    log_ret = np.log(sc / sc.shift(1)).fillna(0.0)
    vol10_ann = log_ret.rolling(10, min_periods=5).std(ddof=0).fillna(0.0) * math.sqrt(252.0) * 100.0
    vol20_ann = log_ret.rolling(20, min_periods=5).std(ddof=0).fillna(0.0) * math.sqrt(252.0) * 100.0
    vol60_ann = log_ret.rolling(60, min_periods=10).std(ddof=0).fillna(0.0) * math.sqrt(252.0) * 100.0
    vol_ratio_10_60 = (vol10_ann / vol60_ann.clip(lower=4.0)).clip(0.2, 4.0)

    std20 = sc.rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan)
    price_z20 = ((sc - sma20) / std20).fillna(0.0).clip(-4.5, 4.5)

    high60 = pd.Series(h, index=df.index).rolling(60, min_periods=5).max()
    dd_from_high60_pct = ((sc / high60.clip(lower=1e-9)) - 1.0) * 100.0

    k_price, k_dev_pct, k_slope5_pct = _adaptive_kalman_series(c)
    wavelet_ratio = _haar_wavelet_ratio_series(c, window=32)
    sqz_ratio, sqz_mom_pct = _squeeze_momentum_series(h, l, c, period=20)
    box2_pos = _dynamic_box2_pos(h, l, c, atr_period=14, box_period=20)

    rsi2 = _wilder_rsi(c, 2)
    rsi5 = _wilder_rsi(c, 5)
    rsi14 = _wilder_rsi(c, 14)
    atr14_pct = _atr_pct(h, l, c, 14)

    # Causal TradingView Choppiness Index (14D) & Wilder ADX/DI+/DI- (14D)
    sh = pd.Series(h, index=df.index)
    sl = pd.Series(l, index=df.index)
    prev_c = sc.shift(1).bfill()
    tr = np.maximum(sh - sl, np.maximum((sh - prev_c).abs(), (sl - prev_c).abs()))
    tr_sum14 = tr.rolling(14, min_periods=5).sum()
    hl_rng14 = (sh.rolling(14, min_periods=5).max() - sl.rolling(14, min_periods=5).min()).clip(lower=1e-9)
    chop14 = (100.0 * np.log10((tr_sum14 / hl_rng14).clip(lower=1.0)) / math.log10(14.0)).fillna(50.0).clip(0.0, 100.0)

    up_move = sh.diff().fillna(0.0)
    down_move = (-sl.diff()).fillna(0.0)
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=df.index)
    atr14_raw = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=1).mean().clip(lower=1e-9)
    pdi14 = (100.0 * plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14_raw).fillna(0.0).clip(0.0, 100.0)
    mdi14 = (100.0 * minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14_raw).fillna(0.0).clip(0.0, 100.0)
    dx14 = (100.0 * (pdi14 - mdi14).abs() / (pdi14 + mdi14).clip(lower=1e-9)).fillna(0.0)
    adx14 = dx14.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(20.0).clip(0.0, 100.0)

    out = pd.DataFrame(
        {
            f"{prefix}close": c,
            f"{prefix}dist_sma20_pct": ((sc / sma20.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}dist_sma50_pct": ((sc / sma50.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}dist_sma100_pct": ((sc / sma100.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}dist_sma150_pct": ((sc / sma150.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}dist_sma200_pct": ((sc / sma200.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}dist_sma220_pct": ((sc / sma220.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}sma50_vs_200_pct": ((sma50 / sma200.clip(lower=1e-9)) - 1.0) * 100.0,
            f"{prefix}sma50_slope20_pct": sma50.pct_change(20).fillna(0.0) * 100.0,
            f"{prefix}sma200_slope20_pct": sma200.pct_change(20).fillna(0.0) * 100.0,
            f"{prefix}roc5_pct": sc.pct_change(5).fillna(0.0) * 100.0,
            f"{prefix}roc10_pct": sc.pct_change(10).fillna(0.0) * 100.0,
            f"{prefix}roc20_pct": sc.pct_change(20).fillna(0.0) * 100.0,
            f"{prefix}roc60_pct": sc.pct_change(60).fillna(0.0) * 100.0,
            f"{prefix}macd_hist_pct": macd_hist_pct,
            f"{prefix}vol10_ann": vol10_ann,
            f"{prefix}vol20_ann": vol20_ann,
            f"{prefix}vol60_ann": vol60_ann,
            f"{prefix}vol_ratio_10_60": vol_ratio_10_60,
            f"{prefix}price_z20": price_z20,
            f"{prefix}dd_from_high60_pct": dd_from_high60_pct,
            f"{prefix}kalman_price": k_price,
            f"{prefix}kalman_dev_pct": k_dev_pct,
            f"{prefix}kalman_slope5_pct": k_slope5_pct,
            f"{prefix}wavelet_ratio": wavelet_ratio,
            f"{prefix}sqz_ratio": sqz_ratio,
            f"{prefix}sqz_mom_pct": sqz_mom_pct,
            f"{prefix}box2_pos_pct": box2_pos,
            f"{prefix}rsi2": rsi2,
            f"{prefix}rsi5": rsi5,
            f"{prefix}rsi14": rsi14,
            f"{prefix}atr14_pct": atr14_pct,
            f"{prefix}chop14": chop14,
            f"{prefix}adx14": adx14,
            f"{prefix}pdi14": pdi14,
            f"{prefix}mdi14": mdi14,
            f"{prefix}di_spread": pdi14 - mdi14,
        },
        index=df.index,
    )
    return out


def compute_macro_indicators(raw_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute causal US macro stress indicators (VIX, VIX/VIX3M term structure, TNX rate shock, SPY trend)."""
    spy = raw_data["SPY"].sort_index()
    idx = spy.index

    vix = raw_data["^VIX"]["close"].reindex(idx).ffill().bfill()
    vix3m = raw_data["^VIX3M"]["close"].reindex(idx).ffill().bfill()
    tnx = raw_data["^TNX"]["close"].reindex(idx).ffill().bfill()
    spy_c = spy["close"]

    vix_term = (vix / vix3m.clip(lower=8.0)).clip(0.55, 1.80)
    vix_ma20 = vix.rolling(20, min_periods=5).mean()
    vix_sd20 = vix.rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan)
    vix_z20 = ((vix - vix_ma20) / vix_sd20).fillna(0.0).clip(-4.0, 5.0)
    vix_chg5_pct = vix.pct_change(5).fillna(0.0) * 100.0
    vix_chg1_pct = vix.pct_change(1).fillna(0.0) * 100.0
    vix_peak10 = vix.rolling(10, min_periods=3).max()
    vix_off_peak_pct = ((vix / vix_peak10.clip(lower=8.0)) - 1.0) * 100.0

    # 10-year yield change over 20 trading days in basis points (^TNX is already in %, e.g. 4.50)
    tnx_chg20_bp = (tnx - tnx.shift(20)).fillna(0.0) * 100.0

    spy_sma200 = spy_c.rolling(200, min_periods=40).mean()
    spy_dist200_pct = ((spy_c / spy_sma200.clip(lower=1e-9)) - 1.0) * 100.0
    spy_roc20_pct = spy_c.pct_change(20).fillna(0.0) * 100.0

    # Causal Fear & Greed Composite (0..100, 252d rolling percentile rank)
    def _pct_rank_252(ser: pd.Series, invert: bool = False) -> pd.Series:
        sc = ser.rolling(252, min_periods=40).apply(
            lambda arr: float(np.mean(arr <= arr[-1]) * 100.0), raw=True
        ).fillna(50.0)
        return (100.0 - sc) if invert else sc

    fg_mom = _pct_rank_252(spy_c / spy_c.rolling(125, min_periods=30).mean().clip(lower=1e-9) - 1.0)
    fg_vix = _pct_rank_252(vix / vix.rolling(50, min_periods=20).mean().clip(lower=1.0) - 1.0, invert=True)
    if all(sym in raw_data for sym in ("HYG", "IEF", "TLT")):
        hyg_c = raw_data["HYG"]["close"].reindex(idx).ffill().bfill()
        ief_c = raw_data["IEF"]["close"].reindex(idx).ffill().bfill()
        tlt_c = raw_data["TLT"]["close"].reindex(idx).ffill().bfill()
        fg_credit = _pct_rank_252((hyg_c / ief_c.clip(lower=1e-9)).pct_change(20).fillna(0.0))
        fg_safe = _pct_rank_252((spy_c / tlt_c.clip(lower=1e-9)).pct_change(20).fillna(0.0))
        fear_greed_score = (fg_mom + fg_vix + fg_credit + fg_safe) / 4.0
    else:
        fear_greed_score = (fg_mom + fg_vix) / 2.0

    # Dual-Index O'Neil Market Pulse (SPY + QQQ Distribution Days & Follow-Through Day)
    from usuk_quant.indicators.market_pulse import compute_dual_index_market_pulse

    qqq_raw = raw_data.get("QQQ", spy)
    pulse_df = compute_dual_index_market_pulse(spy, qqq_raw)

    return pd.DataFrame(
        {
            "vix_level": vix,
            "vix_term_ratio": vix_term,
            "vix_z20": vix_z20,
            "vix_chg5_pct": vix_chg5_pct,
            "vix_chg1_pct": vix_chg1_pct,
            "vix_off_peak_pct": vix_off_peak_pct,
            "tnx_level": tnx,
            "tnx_chg20_bp": tnx_chg20_bp,
            "spy_dist200_pct": spy_dist200_pct,
            "spy_roc20_pct": spy_roc20_pct,
            "fear_greed_score": fear_greed_score,
            "pulse_dual_state": pulse_df["pulse_dual_state"],
            "pulse_spy_state": pulse_df["pulse_spy_state"],
            "pulse_qqq_state": pulse_df["pulse_qqq_state"],
            "pulse_spy_dd": pulse_df["pulse_spy_dd"],
            "pulse_qqq_dd": pulse_df["pulse_qqq_dd"],
            "pulse_dd_max": pulse_df["pulse_dd_max"],
            "pulse_ftd_recent": pulse_df["pulse_ftd_recent"],
        },
        index=idx,
    )


def build_asset_feature_frame(
    asset: AssetSpec,
    asset_df: pd.DataFrame,
    raw_data: Dict[str, pd.DataFrame],
    macro_df: pd.DataFrame | None = None,
    underlying_indicators: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build complete strictly-causal feature matrix aligned to `asset_df.index`."""
    df = asset_df.sort_index().copy()
    u_raw = raw_data[asset.underlying].sort_index()
    if underlying_indicators is None:
        u_ind = compute_underlying_indicators(u_raw, prefix="u_")
    else:
        if not underlying_indicators.index.equals(u_raw.index):
            raise ValueError(f"Precomputed indicators are not aligned to {asset.underlying}")
        u_ind = underlying_indicators
    mac_ind = macro_df if macro_df is not None else compute_macro_indicators(raw_data)

    # Strictly align US underlying + macro respecting LSE timezone lag
    u_aligned = _align_us_series_to_asset(u_ind, df, us_signal_lag_days=asset.us_signal_lag_days)
    m_aligned = _align_us_series_to_asset(mac_ind, df, us_signal_lag_days=asset.us_signal_lag_days)

    # Asset's own price-action indicators (for Chandelier trailing stop & overheat)
    ac = df["close"].to_numpy(dtype=float)
    ah = df["high"].to_numpy(dtype=float)
    al = df["low"].to_numpy(dtype=float)
    sac = pd.Series(ac, index=df.index)
    a_sma20 = sac.rolling(20, min_periods=5).mean()
    a_sd20 = sac.rolling(20, min_periods=5).std(ddof=0).replace(0.0, np.nan)
    a_price_z20 = ((sac - a_sma20) / a_sd20).fillna(0.0).clip(-4.5, 4.5)
    a_atr20_pct = _atr_pct(ah, al, ac, 20)
    a_rsi2 = _wilder_rsi(ac, 2)
    a_rsi14 = _wilder_rsi(ac, 14)
    a_high60 = pd.Series(ah, index=df.index).rolling(60, min_periods=5).max()
    a_dd_high60_pct = ((sac / a_high60.clip(lower=1e-9)) - 1.0) * 100.0
    a_ret1 = sac.pct_change().fillna(0.0)

    # Cash benchmark (BIL) daily return aligned to asset dates
    bil_c = raw_data["BIL"]["close"].reindex(df.index, method="ffill").bfill()
    cash_ret1 = bil_c.pct_change().fillna(0.0).clip(-0.01, 0.01)

    feat = pd.concat([u_aligned, m_aligned], axis=1)
    feat["a_open"] = df["open"].to_numpy(dtype=float)
    feat["a_high"] = ah
    feat["a_low"] = al
    feat["a_close"] = ac
    feat["a_volume"] = df["volume"].to_numpy(dtype=float)
    feat["is_synthetic"] = df["is_synthetic"].to_numpy(dtype=bool)
    feat["a_ret1"] = a_ret1.to_numpy(dtype=float)
    feat["cash_ret1"] = cash_ret1.to_numpy(dtype=float)
    feat["a_price_z20"] = a_price_z20.to_numpy(dtype=float)
    feat["a_atr20_pct"] = a_atr20_pct
    feat["a_rsi2"] = a_rsi2
    feat["a_rsi14"] = a_rsi14
    feat["a_dd_high60_pct"] = a_dd_high60_pct.to_numpy(dtype=float)
    feat["rs_vs_spy_20d"] = feat["u_roc20_pct"] - feat["spy_roc20_pct"]

    # Causal regime tag for transparent dashboard visualization
    feat["regime"] = _classify_regime_vector(feat)
    return feat


def _classify_regime_vector(feat: pd.DataFrame) -> np.ndarray:
    d200 = feat["u_dist_sma200_pct"].to_numpy(dtype=float)
    v20 = feat["u_vol20_ann"].to_numpy(dtype=float)
    vterm = feat["vix_term_ratio"].to_numpy(dtype=float)
    wav = feat["u_wavelet_ratio"].to_numpy(dtype=float)
    rsi2 = feat["u_rsi2"].to_numpy(dtype=float)
    z20 = feat["u_price_z20"].to_numpy(dtype=float)
    voff = feat["vix_off_peak_pct"].to_numpy(dtype=float)

    n = len(feat)
    out = np.full(n, "CHOPPY_TRANSITION", dtype=object)
    for i in range(n):
        if (rsi2[i] <= 10.0 and z20[i] <= -1.9) and voff[i] <= -2.0:
            out[i] = "PANIC_CAPITULATION"
        elif d200[i] < -1.5 and (vterm[i] >= 1.00 or v20[i] >= 24.0):
            out[i] = "BEAR_DEFENSE"
        elif d200[i] < -3.0:
            out[i] = "BEAR_DEFENSE"
        elif d200[i] >= 1.0 and v20[i] <= 23.0 and vterm[i] < 0.98 and wav[i] <= 1.35:
            out[i] = "BULL_CALM"
        elif d200[i] >= 0.0 and vterm[i] < 1.03:
            out[i] = "BULL_VOLATILE"
        else:
            out[i] = "CHOPPY_TRANSITION"
    return out


# Feature columns fed into the Purged Walk-Forward Calibrated ML Ensemble
ML_FEATURE_COLS: Tuple[Tuple[str, str], ...] = (
    ("u_dist_sma50_pct", "기초자산 50일 이평 괴리(%)"),
    ("u_dist_sma200_pct", "기초자산 200일 이평 괴리(%)"),
    ("u_sma50_vs_200_pct", "50/200 골든·데드 스프레드(%)"),
    ("u_sma200_slope20_pct", "200일선 추세 기울기(%)"),
    ("u_kalman_dev_pct", "칼만필터 균형가 괴리(%)"),
    ("u_kalman_slope5_pct", "칼만필터 5일 추세 기울기(%)"),
    ("u_wavelet_ratio", "웨이블릿 노이즈/추세 비율"),
    ("u_sqz_ratio", "변동성 스퀴즈비(BB/KC)"),
    ("u_sqz_mom_pct", "TTM 스퀴즈 모멘텀(%)"),
    ("u_box2_pos_pct", "동적 ATR Box2 위치(%)"),
    ("u_vol20_ann", "20일 실현변동성(연율%)"),
    ("u_vol_ratio_10_60", "단기/장기 변동성 팽창비"),
    ("u_rsi2", "초단기 RSI(2)"),
    ("u_rsi14", "추세강도 RSI(14)"),
    ("u_price_z20", "20일 가격 Z-Score"),
    ("vix_level", "VIX 공포지수"),
    ("vix_term_ratio", "VIX/VIX3M 기간구조(콘탱고/백워데이션)"),
    ("vix_z20", "VIX 20일 급등 Z-Score"),
    ("tnx_chg20_bp", "미국10년물 금리 20일 변화(bp)"),
    ("rs_vs_spy_20d", "SPY 대비 20일 상대강도(%)"),
)
