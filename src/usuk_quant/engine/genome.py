"""Evolvable StrategyGenome & Artistic Multi-Layer Signal Engine for US/UK Leveraged ETFs.

Combines 6 institutional alpha & defense layers proven across US (3x) and UK (3x/4x/5x) ETFs:
1. Hysteresis Macro Trend Anchor (underlying SMA150/200/220) — eliminates whipsaw around long-term trend
2. Forward-Looking Volatility-Drag Control (realized vol targeting + VIX/VIX3M backwardation brake)
3. Watchdog Wavelet & TTM Squeeze Overlay (dampens sideways chop decay, accelerates Kalman breakouts)
4. Artistic Dip-Buy Sniper (catches V-shaped capitulation snaps when RSI(2)/Z-score oversold)
5. Artistic Euphoria Partial Trim (locks partial profits into parabolic blow-off Z-score/RSI overheat)
6. Chandelier ATR Trailing Stop with Adaptive Cooldown + Walk-Forward AI Safe-Regime Probability Tilt
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class StrategyGenome:
    """Interpretable, bounded gene vector controlling artistic entry/exit & risk sizing."""

    # 1. Macro trend anchor & hysteresis
    sma_anchor: int = 200              # 150, 200, or 220 (underlying SMA)
    trend_entry_buf_pct: float = 0.8   # Enter bull regime when underlying > SMA + entry_buf%
    trend_exit_buf_pct: float = -2.2   # Exit bull regime when underlying < SMA + exit_buf%

    # 2. Volatility-drag targeting & forward VIX term-structure brake
    vol_target_ann: float = 28.0       # Underlying 20d ann vol (%) at which full 100% weight is allowed
    vol_scale_power: float = 1.05      # Aggressiveness of vol scaling when vol > vol_target
    vix_term_brake: float = 1.02       # VIX/VIX3M backwardation threshold that slashes exposure
    vix_panic_cut: float = 33.0        # Absolute VIX panic cutoff for trend positions

    # 3. Watchdog Wavelet & Kalman quality overlay
    wavelet_chop_th: float = 1.40      # Wavelet noise ratio above which exposure is dampened
    wavelet_dampen: float = 0.74       # Multiplier in choppy noise regime (0.45..1.0)
    kalman_boost: float = 0.18         # Bonus exposure when Kalman slope5 > 0 & squeeze expanding

    # 4. Artistic Dip-Buy Sniper (mean-reversion rebound catcher)
    dip_rsi2_th: float = 8.0           # Underlying RSI(2) capitulation threshold
    dip_z20_th: float = -2.0           # Underlying 20d Z-score panic threshold
    dip_alloc: float = 0.65            # Tactical bounce weight (0.0 disables dip sniper)
    dip_exit_rsi2: float = 74.0        # Take profit when RSI(2) snaps back above this level

    # 5. Artistic Euphoria Partial Trim (parabolic blow-off profit lock)
    euphoria_z20_th: float = 2.40      # Underlying Z-score overheat threshold
    euphoria_rsi14_th: float = 77.0    # Underlying RSI(14) overheat threshold
    euphoria_trim_to: float = 0.68     # Trim target weight down to this level during extreme overheat

    # 6. Dynamic Chandelier ATR Trailing Stop, Post-Stop Cooldown & AI Meta-Predictor Blend
    atr_trail_mult: float = 3.4        # Chandelier trailing stop distance in asset ATR(20) multiples
    post_stop_days: int = 3            # Brief cooling period after ATR stop to avoid next-day falling-knife
    ml_weight: float = 0.25            # Weight of calibrated Walk-Forward AI probability tilt (0..0.55)
    min_rebalance_delta: float = 0.15  # Anti-churn deadband for weight adjustments

    # 7. Leveraged-ETF Extensions (Watchdog Box2/MACD, Vol-Expansion Drag, TNX Rate Shock, Fast RSI5 Trim)
    # Neutral defaults (1.0 / 0.0) preserve exact backward-compatibility for previously saved Champions.
    vol_exp_th: float = 1.45           # Short/long vol ratio (vol10/vol60) spike threshold
    vol_exp_dampen: float = 1.00       # Exposure multiplier on vol-expansion spike (0.50..1.00)
    box2_breakout_th: float = 78.0     # Watchdog dynamic Box2 breakout threshold (65..92%)
    box2_boost: float = 0.00           # Bonus exposure when Box2 breakout & MACD hist > 0 (0.0..0.25)
    tnx_shock_th_bp: float = 40.0      # 20d 10Y Treasury yield surge threshold in bps (25..80)
    tnx_shock_dampen: float = 1.00     # Exposure multiplier during bond-yield shock (0.55..1.00)
    fast_trim_rsi5: float = 90.0       # Composer-style ultra-short RSI(5) overheat threshold (82..96)
    fast_trim_to: float = 1.00         # Partial profit lock cap on fast RSI(5) overheat (0.55..1.00)
    fg_fear_th: float = 15.0           # Causal Fear & Greed extreme-fear threshold (8..25)
    fg_fear_floor: float = 0.00        # Minimum rebound weight when extreme fear + RSI2<=15 + VIX off-peak (0.0..0.65)
    chop14_th: float = 61.8            # TradingView Choppiness Index (14D) sideways threshold (55..70)
    chop14_dampen: float = 1.00        # Exposure multiplier in high-CHOP sideways chop (0.55..1.00)
    adx14_th: float = 25.0             # TradingView ADX(14) strong-trend threshold (18..35)
    adx14_boost: float = 0.00          # Bonus exposure when ADX>=th & DI+ > DI- (0.00..0.25)
    meta_weight: float = 0.00          # Meta-Labeling bet-sizing strength (0.00..0.50; 0=neutral)
    moe_calm_boost: float = 0.00       # 2-Expert MoE Expert-A calm-bull compounding boost (0.00..0.25)
    moe_stress_dampen: float = 1.00    # 2-Expert MoE Expert-B volatile/transition haircut (0.60..1.00)
    pulse_ftd_boost: float = 0.00      # Dual-Index Market Pulse Follow-Through Day bull acceleration (0.00..0.30)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StrategyGenome":
        valid = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**valid).clipped()

    def clipped(self) -> "StrategyGenome":
        sma_choices = (150, 200, 220)
        sma_val = min(sma_choices, key=lambda x: abs(x - int(round(self.sma_anchor))))
        return StrategyGenome(
            sma_anchor=sma_val,
            trend_entry_buf_pct=float(np.clip(self.trend_entry_buf_pct, -1.5, 4.5)),
            trend_exit_buf_pct=float(np.clip(self.trend_exit_buf_pct, -6.5, 1.0)),
            vol_target_ann=float(np.clip(self.vol_target_ann, 15.0, 50.0)),
            vol_scale_power=float(np.clip(self.vol_scale_power, 0.25, 2.2)),
            vix_term_brake=float(np.clip(self.vix_term_brake, 0.95, 1.15)),
            vix_panic_cut=float(np.clip(self.vix_panic_cut, 22.0, 48.0)),
            wavelet_chop_th=float(np.clip(self.wavelet_chop_th, 1.15, 1.85)),
            wavelet_dampen=float(np.clip(self.wavelet_dampen, 0.45, 1.00)),
            kalman_boost=float(np.clip(self.kalman_boost, 0.0, 0.35)),
            dip_rsi2_th=float(np.clip(self.dip_rsi2_th, 2.0, 18.0)),
            dip_z20_th=float(np.clip(self.dip_z20_th, -3.2, -1.2)),
            dip_alloc=float(np.clip(self.dip_alloc, 0.0, 1.0)),
            dip_exit_rsi2=float(np.clip(self.dip_exit_rsi2, 55.0, 92.0)),
            euphoria_z20_th=float(np.clip(self.euphoria_z20_th, 1.75, 3.2)),
            euphoria_rsi14_th=float(np.clip(self.euphoria_rsi14_th, 68.0, 86.0)),
            euphoria_trim_to=float(np.clip(self.euphoria_trim_to, 0.35, 1.0)),
            atr_trail_mult=float(np.clip(self.atr_trail_mult, 2.2, 6.0)),
            post_stop_days=int(np.clip(int(round(self.post_stop_days)), 0, 8)),
            ml_weight=float(np.clip(self.ml_weight, 0.0, 0.55)),
            min_rebalance_delta=float(np.clip(self.min_rebalance_delta, 0.10, 0.28)),
            vol_exp_th=float(np.clip(self.vol_exp_th, 1.25, 1.95)),
            vol_exp_dampen=float(np.clip(self.vol_exp_dampen, 0.50, 1.00)),
            box2_breakout_th=float(np.clip(self.box2_breakout_th, 65.0, 92.0)),
            box2_boost=float(np.clip(self.box2_boost, 0.0, 0.25)),
            tnx_shock_th_bp=float(np.clip(self.tnx_shock_th_bp, 25.0, 80.0)),
            tnx_shock_dampen=float(np.clip(self.tnx_shock_dampen, 0.55, 1.00)),
            fast_trim_rsi5=float(np.clip(self.fast_trim_rsi5, 82.0, 96.0)),
            fast_trim_to=float(np.clip(self.fast_trim_to, 0.55, 1.00)),
            fg_fear_th=float(np.clip(self.fg_fear_th, 8.0, 25.0)),
            fg_fear_floor=float(np.clip(self.fg_fear_floor, 0.0, 0.65)),
            chop14_th=float(np.clip(self.chop14_th, 55.0, 70.0)),
            chop14_dampen=float(np.clip(self.chop14_dampen, 0.55, 1.00)),
            adx14_th=float(np.clip(self.adx14_th, 18.0, 35.0)),
            adx14_boost=float(np.clip(self.adx14_boost, 0.0, 0.25)),
            meta_weight=float(np.clip(self.meta_weight, 0.0, 0.50)),
            moe_calm_boost=float(np.clip(self.moe_calm_boost, 0.0, 0.25)),
            moe_stress_dampen=float(np.clip(self.moe_stress_dampen, 0.60, 1.00)),
            pulse_ftd_boost=float(np.clip(self.pulse_ftd_boost, 0.0, 0.30)),
        )


def default_genome_for_leverage(leverage: float) -> StrategyGenome:
    """Leverage-aware starting prior (higher leverage -> stricter vol-drag & VIX defense)."""
    if leverage >= 4.5:  # 5x (QQQ5.L)
        return StrategyGenome(
            sma_anchor=200,
            trend_entry_buf_pct=1.0,
            trend_exit_buf_pct=-1.6,
            vol_target_ann=21.0,
            vol_scale_power=1.35,
            vix_term_brake=0.99,
            vix_panic_cut=28.0,
            wavelet_chop_th=1.35,
            wavelet_dampen=0.65,
            kalman_boost=0.16,
            dip_rsi2_th=6.5,
            dip_z20_th=-2.1,
            dip_alloc=0.55,
            dip_exit_rsi2=72.0,
            euphoria_z20_th=2.25,
            euphoria_rsi14_th=76.0,
            euphoria_trim_to=0.62,
            atr_trail_mult=3.0,
            post_stop_days=3,
            ml_weight=0.25,
            min_rebalance_delta=0.16,
            vol_exp_th=1.40,
            vol_exp_dampen=0.75,
            box2_breakout_th=78.0,
            box2_boost=0.10,
            tnx_shock_th_bp=35.0,
            tnx_shock_dampen=0.80,
            fast_trim_rsi5=89.0,
            fast_trim_to=0.75,
        )
    if leverage >= 3.5:  # 4x (SOXL.L)
        return StrategyGenome(
            sma_anchor=200,
            trend_entry_buf_pct=1.2,
            trend_exit_buf_pct=-2.2,
            vol_target_ann=28.0,
            vol_scale_power=1.20,
            vix_term_brake=1.01,
            vix_panic_cut=31.0,
            wavelet_chop_th=1.38,
            wavelet_dampen=0.68,
            kalman_boost=0.18,
            dip_rsi2_th=7.5,
            dip_z20_th=-2.05,
            dip_alloc=0.62,
            dip_exit_rsi2=74.0,
            euphoria_z20_th=2.30,
            euphoria_rsi14_th=77.0,
            euphoria_trim_to=0.65,
            atr_trail_mult=3.2,
            post_stop_days=3,
            ml_weight=0.25,
            min_rebalance_delta=0.16,
            vol_exp_th=1.42,
            vol_exp_dampen=0.78,
            box2_breakout_th=76.0,
            box2_boost=0.12,
            tnx_shock_th_bp=40.0,
            tnx_shock_dampen=0.82,
            fast_trim_rsi5=90.0,
            fast_trim_to=0.78,
        )
    # 3x (TQQQ, SOXL, SMH3.L)
    return StrategyGenome(
        sma_anchor=200,
        trend_entry_buf_pct=0.6,
        trend_exit_buf_pct=-2.5,
        vol_target_ann=32.0,
        vol_scale_power=0.95,
        vix_term_brake=1.03,
        vix_panic_cut=34.0,
        wavelet_chop_th=1.42,
        wavelet_dampen=0.76,
        kalman_boost=0.20,
        dip_rsi2_th=8.0,
        dip_z20_th=-2.0,
        dip_alloc=0.68,
        dip_exit_rsi2=75.0,
        euphoria_z20_th=2.45,
        euphoria_rsi14_th=78.0,
        euphoria_trim_to=0.72,
        atr_trail_mult=3.8,
        post_stop_days=2,
        ml_weight=0.25,
        min_rebalance_delta=0.15,
        vol_exp_th=1.48,
        vol_exp_dampen=0.84,
        box2_breakout_th=75.0,
        box2_boost=0.12,
        tnx_shock_th_bp=45.0,
        tnx_shock_dampen=0.85,
        fast_trim_rsi5=91.0,
        fast_trim_to=0.82,
    )


def generate_artistic_weights(
    feat: pd.DataFrame,
    genome: StrategyGenome,
    ml_probs: Optional[np.ndarray] = None,
    meta_probs: Optional[np.ndarray] = None,
    leverage: float = 3.0,
    stoploss_guard_lookback: int = 18,
    stoploss_guard_max_stops: int = 2,
    stoploss_guard_cooldown: int = 6,
    fast_mode: bool = False,
    dip_cap: float = 1.0,
) -> Tuple[np.ndarray, List[str], List[str], np.ndarray]:
    """Generate strictly causal target weights [0.0..1.0], action tags, Korean reasons, and stop levels.

    Weight `weights[t]` is computed strictly from features at index `t` and applied to day `t+1`.
    """
    g = genome.clipped()
    n = len(feat)
    weights = np.zeros(n, dtype=float)
    action_tags: List[str] = [] if fast_mode else ["INIT_CASH"] * n
    reasons: List[str] = [] if fast_mode else ["초기 대기"] * n
    stop_prices = np.full(n, np.nan, dtype=float)

    anchor_col = f"u_dist_sma{g.sma_anchor}_pct"
    if anchor_col not in feat.columns:
        anchor_col = "u_dist_sma200_pct"

    dist_anchor = feat[anchor_col].to_numpy(dtype=float)
    dist_sma50 = feat["u_dist_sma50_pct"].to_numpy(dtype=float)
    vol20 = feat["u_vol20_ann"].to_numpy(dtype=float)
    vix = feat["vix_level"].to_numpy(dtype=float)
    vix_term = feat["vix_term_ratio"].to_numpy(dtype=float)
    vix_off_peak = feat["vix_off_peak_pct"].to_numpy(dtype=float)
    wav = feat["u_wavelet_ratio"].to_numpy(dtype=float)
    kal_slope = feat["u_kalman_slope5_pct"].to_numpy(dtype=float)
    sqz_mom = feat["u_sqz_mom_pct"].to_numpy(dtype=float)
    rsi2 = feat["u_rsi2"].to_numpy(dtype=float)
    rsi5 = feat["u_rsi5"].to_numpy(dtype=float) if "u_rsi5" in feat.columns else np.full(n, 50.0, dtype=float)
    rsi14 = feat["u_rsi14"].to_numpy(dtype=float)
    z20 = feat["u_price_z20"].to_numpy(dtype=float)
    vol_ratio_10_60 = feat["u_vol_ratio_10_60"].to_numpy(dtype=float) if "u_vol_ratio_10_60" in feat.columns else np.ones(n, dtype=float)
    box2_pos = feat["u_box2_pos_pct"].to_numpy(dtype=float) if "u_box2_pos_pct" in feat.columns else np.full(n, 50.0, dtype=float)
    macd_hist = feat["u_macd_hist_pct"].to_numpy(dtype=float) if "u_macd_hist_pct" in feat.columns else np.zeros(n, dtype=float)
    tnx_chg20 = feat["tnx_chg20_bp"].to_numpy(dtype=float) if "tnx_chg20_bp" in feat.columns else np.zeros(n, dtype=float)
    fg_arr = feat["fear_greed_score"].to_numpy(dtype=float) if "fear_greed_score" in feat.columns else np.full(n, 50.0, dtype=float)
    chop14_arr = feat["u_chop14"].to_numpy(dtype=float) if "u_chop14" in feat.columns else np.full(n, 50.0, dtype=float)
    adx14_arr = feat["u_adx14"].to_numpy(dtype=float) if "u_adx14" in feat.columns else np.full(n, 20.0, dtype=float)
    pdi14_arr = feat["u_pdi14"].to_numpy(dtype=float) if "u_pdi14" in feat.columns else np.zeros(n, dtype=float)
    mdi14_arr = feat["u_mdi14"].to_numpy(dtype=float) if "u_mdi14" in feat.columns else np.zeros(n, dtype=float)
    ftd_arr = feat["pulse_ftd_recent"].to_numpy(dtype=float) if "pulse_ftd_recent" in feat.columns else np.zeros(n, dtype=float)
    a_close = feat["a_close"].to_numpy(dtype=float)
    a_atr20 = feat["a_atr20_pct"].to_numpy(dtype=float)

    has_ml = ml_probs is not None and len(ml_probs) == n
    probs = np.asarray(ml_probs, dtype=float) if has_ml else None
    has_meta = meta_probs is not None and len(meta_probs) == n
    m_probs = np.asarray(meta_probs, dtype=float) if has_meta else None

    in_bull_trend = False
    dip_mode = False
    cur_w = 0.0
    peak_price = 0.0
    entry_price = 0.0
    recent_stop_indices: List[int] = []
    cooldown_left = 0

    stop_min_pct = max(9.0, 3.2 * leverage)
    stop_max_pct = min(36.0, 8.0 * leverage)
    entry_buf = g.trend_entry_buf_pct
    exit_buf = g.trend_exit_buf_pct
    vol_target = g.vol_target_ann
    vol_pow = g.vol_scale_power
    vix_panic = g.vix_panic_cut
    vix_brake_th = g.vix_term_brake
    wav_th = g.wavelet_chop_th
    wav_damp = g.wavelet_dampen
    kal_boost = g.kalman_boost
    ml_w = g.ml_weight
    euph_z = g.euphoria_z20_th
    euph_r14 = g.euphoria_rsi14_th
    euph_trim = g.euphoria_trim_to
    dip_alloc = min(g.dip_alloc, dip_cap)
    dip_r2 = g.dip_rsi2_th
    dip_z = g.dip_z20_th
    dip_exit_r2 = g.dip_exit_rsi2
    atr_mult = g.atr_trail_mult
    post_stop_cd = g.post_stop_days
    min_reb = g.min_rebalance_delta
    vexp_th = g.vol_exp_th
    vexp_damp = g.vol_exp_dampen
    b2_th = g.box2_breakout_th
    b2_boost = g.box2_boost
    tnx_th = g.tnx_shock_th_bp
    tnx_damp = g.tnx_shock_dampen
    f_rsi5 = g.fast_trim_rsi5
    f_trim = g.fast_trim_to
    fg_th = g.fg_fear_th
    fg_floor = g.fg_fear_floor
    chop_th = g.chop14_th
    chop_damp = g.chop14_dampen
    adx_th = g.adx14_th
    adx_boost = g.adx14_boost
    meta_w = g.meta_weight
    moe_calm = g.moe_calm_boost
    moe_stress = g.moe_stress_dampen
    ftd_boost = g.pulse_ftd_boost

    for i in range(n):
        c = a_close[i]
        d_anc = dist_anchor[i]
        d50 = dist_sma50[i]
        v20 = vol20[i]
        if v20 < 5.0:
            v20 = 5.0
        vx = vix[i]
        vt = vix_term[i]
        voff = vix_off_peak[i]
        wr = wav[i]
        ks = kal_slope[i]
        fg_sc = fg_arr[i]
        ch14 = chop14_arr[i]
        adx14 = adx14_arr[i]
        pdi14 = pdi14_arr[i]
        mdi14 = mdi14_arr[i]
        sm = sqz_mom[i]
        r2 = rsi2[i]
        r5 = rsi5[i]
        r14 = rsi14[i]
        zv = z20[i]
        vr = vol_ratio_10_60[i]
        b2 = box2_pos[i]
        mh = macd_hist[i]
        tx = tnx_chg20[i]
        atr_p = a_atr20[i]
        mp = probs[i] if (has_ml and probs is not None) else 0.5
        mtp = m_probs[i] if (has_meta and m_probs is not None) else 0.5

        # 1. Hysteresis Macro Trend state
        if not in_bull_trend:
            if d_anc >= entry_buf:
                in_bull_trend = True
        else:
            if d_anc <= exit_buf:
                in_bull_trend = False

        if cur_w > 0.0:
            if c > peak_price:
                peak_price = c
            trail_dist_pct = atr_mult * atr_p
            if trail_dist_pct < stop_min_pct:
                trail_dist_pct = stop_min_pct
            elif trail_dist_pct > stop_max_pct:
                trail_dist_pct = stop_max_pct
            trail_stop = peak_price * (1.0 - trail_dist_pct * 0.01)
            if not fast_mode:
                stop_prices[i] = trail_stop
        else:
            trail_stop = 0.0

        # 2. Post-Stop / StoplossGuard Cooldown
        if cooldown_left > 0:
            cooldown_left -= 1
            cur_w = 0.0
            dip_mode = False
            weights[i] = 0.0
            if not fast_mode:
                action_tags[i] = "POST_STOP_WAIT"
                reasons[i] = f"손절/방어 후 단기 쿨다운 중 (잔여 {cooldown_left}거래일) · 현금 방어"
            continue

        # 3. Chandelier ATR Trailing Stop (exits into cash with short post-stop cooldown)
        if cur_w > 0.0 and peak_price > 0.0 and c <= trail_stop and (ks < 0.0 or d50 < -1.0):
            cd = post_stop_cd
            if entry_price > 0.0 and (c / entry_price - 1.0) <= -0.04:
                recent_stop_indices = [idx for idx in recent_stop_indices if i - idx <= stoploss_guard_lookback]
                recent_stop_indices.append(i)
                if len(recent_stop_indices) >= stoploss_guard_max_stops:
                    cd = max(cd, stoploss_guard_cooldown)
                    recent_stop_indices.clear()
            dd_from_pk = (1.0 - c / peak_price) * 100.0
            cooldown_left = cd
            cur_w = 0.0
            dip_mode = False
            peak_price = 0.0
            entry_price = 0.0
            weights[i] = 0.0
            if not fast_mode:
                action_tags[i] = "ATR_TRAIL_EXIT"
                reasons[i] = f"ATR 변동성 트레일링 스탑 발동 (고점대비 -{dd_from_pk:.1f}%, {cd}일 쿨다운)"
            continue

        # 4. Active Dip-Buy Sniper Hold
        if dip_mode:
            if r2 >= dip_exit_r2 or zv >= 0.35 or in_bull_trend:
                dip_mode = False
            else:
                if vx > vix_panic + 12.0 and voff > -1.0:
                    dip_mode = False
                else:
                    weights[i] = cur_w
                    if not fast_mode:
                        action_tags[i] = "DIP_SNIPER_HOLD"
                        reasons[i] = f"낙폭과대 반등 스나이퍼 보유 중 (RSI2={r2:.1f}, 목표청산>{dip_exit_r2:.0f})"
                    continue

        # 5. Compute desired target weight
        tag = "TREND_HOLD"
        reason_txt = ""
        dip_buy = False
        if in_bull_trend:
            vol_ratio = vol_target / v20
            target_w = 1.0 if vol_ratio >= 1.0 else (vol_ratio ** vol_pow)
            reason_parts = [f"상승추세(SMA{g.sma_anchor} {d_anc:+.1f}%)"] if not fast_mode else None

            if vx >= vix_panic:
                target_w = 0.0
                cooldown_left = post_stop_cd
                if not fast_mode:
                    tag = "VIX_PANIC_EXIT"
                    reason_parts.append(f"VIX 공포({vx:.1f}) 전량 방어")
            elif vt >= vix_brake_th:
                excess = (vt - vix_brake_th) / 0.12
                brake = 1.0 - 0.80 * excess
                if brake < 0.0:
                    brake = 0.0
                elif brake > 0.65:
                    brake = 0.65
                target_w *= brake
                if not fast_mode:
                    tag = "VIX_TERM_BRAKE"
                    reason_parts.append(f"VIX 백워데이션({vt:.2f}) 비중축소")

            if target_w > 0.0 and wr > wav_th:
                target_w *= wav_damp
                if not fast_mode:
                    if tag == "TREND_HOLD":
                        tag = "CHOP_DAMPEN"
                    reason_parts.append(f"웨이블릿 노이즈({wr:.2f}) 감속")

            # TradingView Choppiness Index (14D) sideways drag shield
            if target_w > 0.0 and chop_damp < 0.999 and ch14 >= chop_th:
                target_w *= chop_damp
                if not fast_mode:
                    if tag == "TREND_HOLD":
                        tag = "CHOP_DAMPEN"
                    reason_parts.append(f"횡보장 CHOP14({ch14:.1f}) 감속")

            # Short-term realized vol expansion brake (vol10 / vol60 spike -> pre-emptive drag shield)
            if target_w > 0.0 and vexp_damp < 0.999 and vr >= vexp_th:
                target_w *= vexp_damp
                if not fast_mode:
                    if tag == "TREND_HOLD":
                        tag = "VOL_EXP_BRAKE"
                    reason_parts.append(f"단기변동성 급팽창({vr:.2f}x) 감속")

            # 10Y Treasury Yield shock guard (20d jump >= tnx_shock_th_bp -> rate-tantrum defense)
            if target_w > 0.0 and tnx_damp < 0.999 and tx >= tnx_th:
                target_w *= tnx_damp
                if not fast_mode:
                    if tag == "TREND_HOLD":
                        tag = "RATE_SHOCK_TRIM"
                    reason_parts.append(f"금리급등({tx:+.0f}bp) 방어축소")

            if target_w > 0.0 and ks > 0.20 and sm > 0.0:
                target_w += kal_boost
                if target_w > 1.0:
                    target_w = 1.0
                if not fast_mode:
                    reason_parts.append("칼만·스퀴즈 모멘텀 가속")

            # Watchdog dynamic ATR Box2 + MACD Histogram breakout boost
            if target_w > 0.0 and b2_boost > 0.001 and b2 >= b2_th and mh > 0.0:
                target_w += b2_boost
                if target_w > 1.0:
                    target_w = 1.0
                if not fast_mode:
                    reason_parts.append(f"와치독 Box2({b2:.0f}%)·MACD 돌파가속")

            # TradingView ADX(14) + DI+ strong-trend compounding boost
            if target_w > 0.0 and adx_boost > 0.001 and adx14 >= adx_th and pdi14 > mdi14:
                target_w += adx_boost
                if target_w > 1.0:
                    target_w = 1.0
                if not fast_mode:
                    reason_parts.append(f"강추세 ADX14({adx14:.0f})·DI+ 가속")

            # Dual-Index Market Pulse Follow-Through Day (FTD) institutional recovery boost
            if target_w > 0.0 and ftd_boost > 0.001 and ftd_arr[i] >= 1.0:
                target_w += ftd_boost
                if target_w > 1.0:
                    target_w = 1.0
                if not fast_mode:
                    reason_parts.append("팔로스루(FTD) 기관복귀 가속")

            if has_ml and ml_w > 0.0 and target_w > 0.0:
                ml_tilt = (mp - 0.50) * 2.0 * ml_w
                target_w += ml_tilt
                if target_w < 0.0:
                    target_w = 0.0
                elif target_w > 1.0:
                    target_w = 1.0
                if not fast_mode:
                    if ml_tilt >= 0.04:
                        reason_parts.append(f"AI안전국면({mp*100:.0f}%) 상향")
                    elif ml_tilt <= -0.04:
                        reason_parts.append(f"AI위험경보({mp*100:.0f}%) 방어축소")

            # Strategy 3: 2-Expert Mixture-of-Experts (Expert A: Calm Bull Compounder vs Expert B: Stress Defender)
            if target_w > 0.0 and (moe_calm > 0.001 or moe_stress < 0.999):
                g_calm = (mp - 0.45) / 0.25
                if g_calm < 0.0:
                    g_calm = 0.0
                elif g_calm > 1.0:
                    g_calm = 1.0
                if moe_calm > 0.001 and v20 <= vol_target and vt < 0.98 and ch14 < 56.0:
                    target_w = min(1.0, target_w + moe_calm * g_calm)
                    if not fast_mode and moe_calm * g_calm >= 0.03:
                        reason_parts.append("MoE 강세전문가 가속")
                elif moe_stress < 0.999 and (v20 > vol_target or ch14 >= 58.0 or vt >= 0.99):
                    stress_mult = 1.0 - (1.0 - moe_stress) * (1.0 - g_calm)
                    target_w *= stress_mult
                    if not fast_mode and stress_mult <= 0.94:
                        reason_parts.append("MoE 방어전문가 감속")

            # Strategy 2: López de Prado Meta-Labeling dynamic bet-sizing
            if has_meta and meta_w > 0.001 and target_w > 0.0:
                meta_mult = 1.0 + (mtp - 0.50) * 2.0 * meta_w
                if meta_mult < 0.40:
                    meta_mult = 0.40
                elif meta_mult > 1.15:
                    meta_mult = 1.15
                target_w *= meta_mult
                if target_w > 1.0:
                    target_w = 1.0
                if not fast_mode and abs(meta_mult - 1.0) >= 0.05:
                    reason_parts.append(f"Meta-Label({mtp*100:.0f}%) 베팅조절")

            if target_w > euph_trim and zv >= euph_z and r14 >= euph_r14:
                target_w = euph_trim
                if not fast_mode:
                    tag = "EUPHORIA_TRIM"
                    reason_parts.append(f"과열분할익절(Z={zv:+.2f}, RSI14={r14:.0f})")
            elif target_w > f_trim and f_trim < 0.999 and r5 >= f_rsi5 and zv >= 1.75:
                target_w = f_trim
                if not fast_mode:
                    tag = "EUPHORIA_TRIM"
                    reason_parts.append(f"단기과열 분할익절(RSI5={r5:.0f}, Z={zv:+.2f})")

            if target_w < 0.14:
                target_w = 0.0
                if not fast_mode:
                    if tag == "TREND_HOLD":
                        tag = "VOL_DEFENSE_CASH"
                    reason_parts.append("고변동성 현금대피")

            if not fast_mode:
                reason_txt = " · ".join(reason_parts)
        else:
            can_dip = (
                dip_alloc >= 0.15
                and r2 <= dip_r2
                and zv <= dip_z
                and (voff <= -1.5 or vt < 1.16)
            )
            early_rev = (
                d_anc > (exit_buf - 3.0)
                and d50 > 0.6
                and ks > 0.40
                and sm > 0.12
                and vt < 0.97
                and vx < 24.0
                and (not has_ml or mp >= 0.55)
            )

            if can_dip:
                target_w = dip_alloc * (0.65 if (has_ml and mp < 0.38) else 1.0)
                dip_mode = True
                dip_buy = True
                if not fast_mode:
                    tag = "DIP_SNIPER_BUY"
                    reason_txt = f"낙폭과대 스나이퍼 매수 (RSI2={r2:.1f}, Z={zv:+.2f}, VIX고점대비 {voff:+.1f}%)"
            elif early_rev:
                vol_ratio = vol_target / v20
                base_v = 1.0 if vol_ratio >= 1.0 else (vol_ratio ** vol_pow)
                target_w = min(0.75, base_v * 0.80)
                if not fast_mode:
                    tag = "EARLY_REVERSAL_BUY"
                    reason_txt = f"바닥전환 선제 진입 (50일선 돌파 +{d50:.1f}%, 칼만상승, AI={mp*100:.0f}%)"
            else:
                target_w = 0.0
                if not fast_mode:
                    tag = "BEAR_DEFENSE_CASH"
                    reason_txt = f"하락추세 현금방어 (SMA{g.sma_anchor} {d_anc:+.1f}%, VIX={vx:.1f})"

        # Extreme Fear + Oversold + VIX Peak-Out Rebound Boost (C_FEAR_BOOST)
        fear_w = fg_floor if in_bull_trend else min(fg_floor, dip_cap)
        if fear_w > 0.05 and target_w < fear_w and fg_sc <= fg_th and r2 <= 15.0 and voff <= -1.5:
            target_w = fear_w
            dip_buy = not in_bull_trend
            if not fast_mode:
                tag = "FEAR_SNIPER_BUY"
                reason_txt = f"극단공포 반등포착 (F&G={fg_sc:.1f}≤{fg_th:.0f}, RSI2={r2:.1f}, VIX고점대비 {voff:+.1f}%)"

        # 6. Anti-churn rebalance band (never keeps a dip buy above its cap)
        prev_w = cur_w
        if (
            (target_w == 0.0 and prev_w > 0.0)
            or (prev_w == 0.0 and target_w >= 0.15)
            or abs(target_w - prev_w) >= min_reb
            or (dip_buy and prev_w > dip_cap)
        ):
            cur_w = round(target_w, 3)
            if cur_w < 0.0:
                cur_w = 0.0
            elif cur_w > 1.0:
                cur_w = 1.0
            if prev_w == 0.0 and cur_w > 0.0:
                entry_price = c
                peak_price = c
                if not fast_mode and tag == "TREND_HOLD":
                    tag = "STRONG_BUY" if cur_w >= 0.80 else "TREND_ENTRY"
            elif prev_w > 0.0 and cur_w == 0.0:
                entry_price = 0.0
                peak_price = 0.0
                if not fast_mode and tag in ("TREND_HOLD", "CHOP_DAMPEN"):
                    tag = "TREND_EXIT"
            elif not fast_mode and cur_w > prev_w + 0.05 and tag == "TREND_HOLD":
                tag = "SCALE_IN"
            elif not fast_mode and cur_w < prev_w - 0.05 and tag == "TREND_HOLD":
                tag = "SCALE_OUT"

        weights[i] = cur_w
        if not fast_mode:
            action_tags[i] = tag
            reasons[i] = reason_txt

    return weights, action_tags, reasons, stop_prices
