"""Synthetic leveraged ETP long-history extender with empirical overlap calibration.

UK LSE leveraged ETPs (QQQ5.L, SOXL.L, SMH3.L) have shorter live histories (2.7 to 5 years)
than US equivalents (TQQQ, SOXL, 16+ years). This module:
1. Calibrates daily leverage beta & financing drag against actual live overlap.
2. Reconstructs pre-listing daily OHLCV back to 2010 using the 1x underlying + BIL short rate.
3. Splices synthetic history strictly BEFORE the live listing date, preserving 100% real data
   from the listing date onward, while tagging every bar with `is_synthetic`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from usuk_quant.config import AssetSpec


@dataclass
class SyntheticCalibration:
    asset_key: str
    overlap_days: int
    daily_corr: float
    fitted_leverage: float
    annual_drag_pct: float
    synthetic_start: str
    actual_start: str

    def to_dict(self) -> dict:
        return {
            "asset_key": self.asset_key,
            "overlap_days": self.overlap_days,
            "daily_corr": round(self.daily_corr, 4),
            "fitted_leverage": round(self.fitted_leverage, 3),
            "annual_drag_pct": round(self.annual_drag_pct, 2),
            "synthetic_start": self.synthetic_start,
            "actual_start": self.actual_start,
        }


def build_extended_leveraged_series(
    asset: AssetSpec,
    actual_df: pd.DataFrame,
    underlying_df: pd.DataFrame,
    cash_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, SyntheticCalibration]:
    """Splice calibrated synthetic pre-listing history before actual exchange OHLCV.

    Returns (extended_df, calibration_report).
    All bars on or after `actual_df.index[0]` remain 100% unmodified real exchange prices.
    """
    actual = actual_df.sort_index().copy()
    actual["is_synthetic"] = False
    actual_start = actual.index[0]

    # Align underlying & cash returns
    u_ret = underlying_df["close"].pct_change().fillna(0.0)
    c_ret = cash_df["close"].pct_change().reindex(underlying_df.index).fillna(0.0)

    # Measure empirical tracking correlation on overlapping dates
    overlap_idx = actual.index.intersection(underlying_df.index)
    if len(overlap_idx) >= 30:
        a_ov = actual.loc[overlap_idx, "close"].pct_change().dropna()
        u_ov = underlying_df.loc[overlap_idx, "close"].pct_change().reindex(a_ov.index).dropna()
        common = a_ov.index.intersection(u_ov.index)
        if len(common) >= 20:
            x = u_ov.loc[common].to_numpy(dtype=float)
            y = a_ov.loc[common].to_numpy(dtype=float)
            corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 0.0
            # Fit leverage beta on non-lagged (or same-day) returns for diagnostic transparency
            slope = float(np.cov(x, y)[0, 1] / max(1e-12, np.var(x)))
            fitted_lev = float(np.clip(slope, asset.leverage * 0.65, asset.leverage * 1.15))
            # Empirical excess drag beyond theoretical L*u - (L-1)*r_cash
            c_ov = c_ret.reindex(common).fillna(0.0).to_numpy(dtype=float)
            resid = y - (asset.leverage * x - (asset.leverage - 1.0) * c_ov)
            emp_annual_drag = float(np.clip(-np.mean(resid) * 252.0 * 100.0, 0.5, 8.0))
        else:
            corr, fitted_lev, emp_annual_drag = 0.0, asset.leverage, asset.annual_fee_pct + 0.75
    else:
        corr, fitted_lev, emp_annual_drag = 0.0, asset.leverage, asset.annual_fee_pct + 0.75

    # Pre-listing dates in underlying
    pre_underlying = underlying_df.loc[underlying_df.index < actual_start].copy()
    if len(pre_underlying) < 20:
        calib = SyntheticCalibration(
            asset_key=asset.key,
            overlap_days=int(len(overlap_idx)),
            daily_corr=corr,
            fitted_leverage=fitted_lev,
            annual_drag_pct=emp_annual_drag,
            synthetic_start=actual_start.strftime("%Y-%m-%d"),
            actual_start=actual_start.strftime("%Y-%m-%d"),
        )
        return actual, calib

    # Build synthetic daily returns for pre-listing dates (including conservative margin + fee drag)
    # Daily cost = management fee + (L - 1) * (cash_rate + 0.6% financing spread) / 252
    pre_u_ret = u_ret.reindex(pre_underlying.index).fillna(0.0).to_numpy(dtype=float)
    pre_c_ret = c_ret.reindex(pre_underlying.index).fillna(0.0).to_numpy(dtype=float)
    daily_fee_spread = (asset.annual_fee_pct / 100.0 + (asset.leverage - 1.0) * 0.006) / 252.0

    # Apply LSE airbag floor if applicable (approximate intraday reset dampener)
    syn_ret = asset.leverage * pre_u_ret - (asset.leverage - 1.0) * pre_c_ret - daily_fee_spread
    if asset.airbag_trigger_pct is not None:
        # Realistic downside cushion if underlying drops > airbag trigger in a single day
        syn_ret = np.where(
            pre_u_ret <= -(asset.airbag_trigger_pct / 100.0),
            np.maximum(syn_ret, -0.78),
            syn_ret,
        )
    syn_ret = np.clip(syn_ret, -0.92, 1.50)

    # Compound synthetic close and splice seamlessly to actual first close
    cum = np.cumprod(1.0 + syn_ret)
    # Bridge day return from last pre-listing day to actual_start
    bridge_u_ret = 0.0
    if actual_start in underlying_df.index:
        prev_pos = underlying_df.index.get_loc(pre_underlying.index[-1])
        cur_pos = underlying_df.index.get_loc(actual_start)
        if isinstance(prev_pos, int) and isinstance(cur_pos, int):
            p0 = float(underlying_df["close"].iloc[prev_pos])
            p1 = float(underlying_df["close"].iloc[cur_pos])
            if p0 > 0:
                bridge_u_ret = (p1 / p0) - 1.0
    bridge_ret = float(np.clip(asset.leverage * bridge_u_ret - daily_fee_spread, -0.80, 1.0))
    anchor_last_pre = float(actual["close"].iloc[0]) / max(0.05, 1.0 + bridge_ret)
    syn_close = cum * (anchor_last_pre / cum[-1])

    # Synthesize realistic OHLC intraday envelope scaled by leverage
    u_close = pre_underlying["close"].to_numpy(dtype=float)
    u_open = pre_underlying["open"].to_numpy(dtype=float)
    u_high = pre_underlying["high"].to_numpy(dtype=float)
    u_low = pre_underlying["low"].to_numpy(dtype=float)

    prev_syn = np.concatenate(([syn_close[0] / max(0.05, 1.0 + syn_ret[0])], syn_close[:-1]))
    prev_u = np.concatenate(([u_open[0]], u_close[:-1]))
    gap_u = (u_open - prev_u) / np.maximum(1e-9, prev_u)
    hi_u = (u_high - u_close) / np.maximum(1e-9, u_close)
    lo_u = (u_low - u_close) / np.maximum(1e-9, u_close)

    syn_open = np.maximum(1e-6, prev_syn * np.clip(1.0 + asset.leverage * gap_u, 0.25, 2.2))
    syn_high = np.maximum.reduce([syn_open, syn_close, syn_close * np.clip(1.0 + asset.leverage * hi_u, 1.0, 2.2)])
    syn_low = np.maximum(1e-6, np.minimum.reduce([syn_open, syn_close, syn_close * np.clip(1.0 + asset.leverage * lo_u, 0.20, 1.0)]))

    syn_df = pd.DataFrame(
        {
            "open": syn_open,
            "high": syn_high,
            "low": syn_low,
            "close": syn_close,
            "raw_close": syn_close,
            "volume": pre_underlying["volume"].to_numpy(dtype=float),
            "is_synthetic": True,
        },
        index=pre_underlying.index,
    )
    syn_df.index.name = "date"

    extended = pd.concat([syn_df, actual], axis=0).sort_index()
    extended = extended[~extended.index.duplicated(keep="last")]

    calib = SyntheticCalibration(
        asset_key=asset.key,
        overlap_days=int(len(overlap_idx)),
        daily_corr=corr,
        fitted_leverage=fitted_lev,
        annual_drag_pct=emp_annual_drag,
        synthetic_start=extended.index[0].strftime("%Y-%m-%d"),
        actual_start=actual_start.strftime("%Y-%m-%d"),
    )
    return extended, calib


def build_all_extended_datasets(
    raw_data: Dict[str, pd.DataFrame],
    assets: Tuple[AssetSpec, ...],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, SyntheticCalibration]]:
    """Build extended (synthetic + actual) datasets for all target leveraged ETFs."""
    extended_map: Dict[str, pd.DataFrame] = {}
    calib_map: Dict[str, SyntheticCalibration] = {}
    cash_df = raw_data["BIL"]

    for asset in assets:
        ext_df, calib = build_extended_leveraged_series(
            asset=asset,
            actual_df=raw_data[asset.ticker],
            underlying_df=raw_data[asset.underlying],
            cash_df=cash_df,
        )
        extended_map[asset.key] = ext_df
        calib_map[asset.key] = calib

    return extended_map, calib_map
