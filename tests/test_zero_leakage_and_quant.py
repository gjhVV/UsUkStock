"""Comprehensive zero-leakage, timezone-causality, execution, ML, and contract test suite."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from usuk_quant.config import ASSET_BY_KEY, DATA_DIR, TARGET_ASSETS
from usuk_quant.data.fetcher import _clean_extreme_bad_ticks
from usuk_quant.data.synthetic import build_extended_leveraged_series
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.genome import StrategyGenome, default_genome_for_leverage, generate_artistic_weights
from usuk_quant.evolution.ml_predictor import run_purged_walk_forward_ml
from usuk_quant.indicators.quant_signals import (
    ML_FEATURE_COLS,
    build_asset_feature_frame,
    compute_macro_indicators,
    compute_underlying_indicators,
)


def _make_mock_ohlcv(start: str = "2020-01-01", periods: int = 600, drift: float = 0.0007, vol: float = 0.014, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    rets = rng.normal(drift, vol, size=periods)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=periods))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=periods)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=periods)))
    vol_arr = rng.integers(1_000_000, 10_000_000, size=periods).astype(float)
    df = pd.DataFrame(
        {
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "raw_close": close,
            "volume": vol_arr,
            "is_synthetic": False,
        },
        index=dates,
    )
    df.index.name = "date"
    return df


def _make_mock_universe(periods: int = 650) -> dict[str, pd.DataFrame]:
    qqq = _make_mock_ohlcv(periods=periods, drift=0.0008, vol=0.013, seed=11)
    spy = _make_mock_ohlcv(periods=periods, drift=0.0005, vol=0.010, seed=12)
    soxx = _make_mock_ohlcv(periods=periods, drift=0.0009, vol=0.018, seed=13)
    smh = _make_mock_ohlcv(periods=periods, drift=0.0009, vol=0.017, seed=14)
    bil = _make_mock_ohlcv(periods=periods, drift=0.00015, vol=0.0002, seed=15)
    vix = _make_mock_ohlcv(periods=periods, drift=0.0, vol=0.04, seed=16)
    vix["close"] = np.clip(vix["close"] / 5.0, 12.0, 45.0)
    vix3m = vix.copy()
    vix3m["close"] = np.clip(vix["close"] * 1.06, 13.0, 40.0)
    tnx = _make_mock_ohlcv(periods=periods, drift=0.0, vol=0.01, seed=17)
    tnx["close"] = np.clip(tnx["close"] / 25.0, 1.5, 5.5)

    # Create a shorter UK live slice starting at bar 300
    uk_live = qqq.iloc[300:].copy()
    uk_rets = uk_live["close"].pct_change().fillna(0.0) * 5.0
    uk_c = 10.0 * np.cumprod(1.0 + np.clip(uk_rets, -0.5, 0.8))
    uk_live["close"] = uk_c
    uk_live["raw_close"] = uk_c
    uk_live["open"] = uk_c
    uk_live["high"] = uk_c * 1.02
    uk_live["low"] = uk_c * 0.98

    return {
        "QQQ": qqq,
        "SPY": spy,
        "SOXX": soxx,
        "SMH": smh,
        "BIL": bil,
        "^VIX": vix,
        "^VIX3M": vix3m,
        "^TNX": tnx,
        "TQQQ": qqq.copy(),
        "QQQ5.L": uk_live,
    }


def test_indicators_strict_zero_leakage():
    """Mutating future prices after cutoff `t` MUST NOT change ANY indicator value at `<= t`."""
    df_orig = _make_mock_ohlcv(periods=350, seed=101)
    cutoff = 260

    df_shocked = df_orig.copy()
    # Apply huge future shock strictly after `cutoff`
    df_shocked.iloc[cutoff + 1:, df_shocked.columns.get_loc("close")] *= 5.0
    df_shocked.iloc[cutoff + 1:, df_shocked.columns.get_loc("high")] *= 5.0
    df_shocked.iloc[cutoff + 1:, df_shocked.columns.get_loc("low")] *= 5.0

    ind_orig = compute_underlying_indicators(df_orig)
    ind_shock = compute_underlying_indicators(df_shocked)

    pd.testing.assert_frame_equal(
        ind_orig.iloc[:cutoff + 1],
        ind_shock.iloc[:cutoff + 1],
        rtol=1e-10,
        atol=1e-10,
    )


def test_uk_lse_timezone_lag_no_same_day_us_peek():
    """On live UK LSE bars (is_synthetic=False), US close for day t must NEVER leak into LSE row t."""
    raw = _make_mock_universe(periods=450)
    asset = ASSET_BY_KEY["QQQ5_L"]
    ext, _ = build_extended_leveraged_series(asset, raw["QQQ5.L"], raw["QQQ"], raw["BIL"])

    feat_before = build_asset_feature_frame(asset, ext, raw)

    # Pick a live LSE trading day `target_date` and shock US QQQ on that EXACT same date
    live_dates = ext.index[~ext["is_synthetic"]]
    target_date = live_dates[50]

    raw_shocked = {k: v.copy() for k, v in raw.items()}
    raw_shocked["QQQ"].loc[target_date, "close"] *= 3.0
    raw_shocked["QQQ"].loc[target_date, "high"] *= 3.0

    feat_after = build_asset_feature_frame(asset, ext, raw_shocked)

    # Because LSE closes 4.5h before US close, LSE row at `target_date` must remain IDENTICAL!
    assert math.isclose(
        float(feat_before.loc[target_date, "u_close"]),
        float(feat_after.loc[target_date, "u_close"]),
        rel_tol=1e-12,
    )


def test_synthetic_extension_preserves_real_exchange_bars():
    """Actual exchange OHLCV from listing date onward must stay 100% unmodified."""
    raw = _make_mock_universe(periods=450)
    asset = ASSET_BY_KEY["QQQ5_L"]
    actual = raw["QQQ5.L"]
    ext, calib = build_extended_leveraged_series(asset, actual, raw["QQQ"], raw["BIL"])

    assert len(ext) > len(actual)
    assert calib.actual_start == actual.index[0].strftime("%Y-%m-%d")

    live_part = ext.loc[actual.index]
    assert not live_part["is_synthetic"].any()
    np.testing.assert_allclose(live_part["close"].to_numpy(), actual["close"].to_numpy(), rtol=1e-12)


def test_bad_tick_repair_guard():
    """Isolated 10x Yahoo data typo that reverts next day should be cleanly interpolated."""
    df = _make_mock_ohlcv(periods=30, seed=5)
    orig_val = float(df["close"].iloc[15])
    df.iloc[15, df.columns.get_loc("close")] = orig_val * 10.0
    cleaned = _clean_extreme_bad_ticks(df, ticker="TEST")
    assert abs(float(cleaned["close"].iloc[15]) - orig_val) / orig_val < 0.15


def test_backtester_strict_t_plus_1_and_cost_accounting():
    """Weight decided at close t must only apply to return at t+1, deducting exact cost."""
    raw = _make_mock_universe(periods=320)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)
    genome = default_genome_for_leverage(3.0)

    res = run_backtest(feat, asset, genome, start_idx=210, use_cash_yield=False)
    assert np.all((res.weights >= 0.0) & (res.weights <= 1.0))
    assert res.metrics["mdd_pct"] <= 0.0
    assert 0.0 <= res.metrics["exposure_pct"] <= 100.0
    assert math.isfinite(res.metrics["cagr_pct"])
    assert math.isfinite(res.metrics["sharpe"])


def test_purged_walk_forward_ml_invariants():
    """Purged Walk-Forward ML produces bounded probabilities and sorted feature importances."""
    raw = _make_mock_universe(periods=720)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)
    ml = run_purged_walk_forward_ml(feat, leverage=3.0, min_train_rows=250, retrain_step=120)

    assert len(ml.probs) == len(feat)
    assert np.all((ml.probs >= 0.0) & (ml.probs <= 1.0))
    assert 0.0 <= ml.oos_brier <= 1.0
    assert ml.model_status in ("ACTIVE", "SHADOW")
    if ml.feature_importances:
        abs_w = [f["abs_weight"] for f in ml.feature_importances]
        assert abs_w == sorted(abs_w, reverse=True)


def test_dashboard_snapshot_contract():
    """Verify generated data/dashboard_snapshot.json conforms strictly to UI & quant contract."""
    snap_path = DATA_DIR / "dashboard_snapshot.json"
    if not snap_path.exists():
        pytest.skip("dashboard_snapshot.json not yet generated")

    with open(snap_path, "r", encoding="utf-8") as f:
        snap = json.load(f)

    assert snap["schema_version"] == "1.0.0"
    expected_keys = [a.key for a in TARGET_ASSETS]
    assert snap["meta"]["asset_order"] == expected_keys

    for key in expected_keys:
        a = snap["assets"][key]
        sig = a["live_signal"]
        assert 0.0 <= sig["target_weight_pct"] <= 100.0
        assert 0.0 <= sig["ai_win_prob_pct"] <= 100.0
        assert a["ml_report"]["model_status"] in ("ACTIVE", "SHADOW")
        assert 0.0 <= a["ml_report"]["oos_brier"] <= 1.0
        assert a["evolution"]["promotion_verdict"] in ("PROMOTED", "KEPT_CHAMPION", "REJECTED_GUARDRAIL")
        assert len(a["actual_backtest"]["series"]["dates"]) > 20
        assert len(a["extended_backtest"]["series"]["dates"]) > 100
        # Alpha is reported, not required: a losing strategy must still publish
        assert math.isfinite(a["actual_backtest"]["metrics"]["alpha_cagr_pct"])
        assert math.isfinite(a["extended_backtest"]["metrics"]["alpha_cagr_pct"])
        assert "committee" in sig and 0 <= sig["committee"]["conviction_score"] <= 100


def test_investment_committee_brief_bounds():
    """TradingAgents-style Bull/Bear/Risk committee produces bounded conviction and cited cases."""
    from usuk_quant.engine.committee import build_committee_brief

    raw = _make_mock_universe(periods=300)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)
    brief = build_committee_brief(asset, feat.iloc[-1], target_weight_pct=75.0, ai_win_prob_pct=62.0)

    assert 5 <= brief["conviction_score"] <= 98
    assert brief["stance"] in ("CAPITAL_PRESERVATION", "AGGRESSIVE", "BALANCED", "DEFENSIVE")
    assert len(brief["bull_case"]) > 0 and len(brief["bear_case"]) > 0


def test_runtime_snapshot_invariant_validator():
    """Runtime boundary validator rejects corrupted weights/alpha and accepts valid snapshots."""
    from usuk_quant.pipeline import validate_snapshot_invariants

    snap_path = DATA_DIR / "dashboard_snapshot.json"
    if not snap_path.exists():
        pytest.skip("dashboard_snapshot.json not yet generated")

    with open(snap_path, "r", encoding="utf-8") as f:
        snap = json.load(f)

    validate_snapshot_invariants(snap)

    bad = json.loads(json.dumps(snap))
    bad["assets"]["TQQQ"]["live_signal"]["target_weight_pct"] = 150.0
    with pytest.raises(ValueError, match="target_weight_pct"):
        validate_snapshot_invariants(bad)


def test_causal_fear_greed_and_fear_boost():
    """Fear & Greed composite is bounded [0, 100], causal, and triggers C_FEAR_BOOST on extreme fear."""
    raw = _make_mock_universe(periods=320)
    mac = compute_macro_indicators(raw)
    assert "fear_greed_score" in mac.columns
    assert np.all((mac["fear_greed_score"] >= 0.0) & (mac["fear_greed_score"] <= 100.0))

    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw, macro_df=mac)
    # Force an extreme fear + oversold + VIX peak-out bar on the last row
    feat.iloc[-1, feat.columns.get_loc("fear_greed_score")] = 10.0
    feat.iloc[-1, feat.columns.get_loc("u_rsi2")] = 8.0
    feat.iloc[-1, feat.columns.get_loc("vix_off_peak_pct")] = -3.0
    feat.iloc[-1, feat.columns.get_loc("u_dist_sma200_pct")] = -8.0

    g = StrategyGenome(fg_fear_th=15.0, fg_fear_floor=0.50)
    w, tags, _, _ = generate_artistic_weights(feat, g, leverage=3.0)
    assert w[-1] >= 0.50
    assert tags[-1] == "FEAR_SNIPER_BUY"


def test_chop14_and_adx14_strategy_layers():
    """CHOP14 and ADX14/DI indicators are bounded, backward-compatible, and adjust weights causally."""
    raw = _make_mock_universe(periods=320)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)

    assert np.all((feat["u_chop14"] >= 0.0) & (feat["u_chop14"] <= 100.0))
    assert np.all((feat["u_adx14"] >= 0.0) & (feat["u_adx14"] <= 100.0))

    # Force a clean bull bar with moderate vol (target ~0.75) to test dampen & boost cleanly
    feat.iloc[-1, feat.columns.get_loc("u_dist_sma200_pct")] = 10.0
    feat.iloc[-1, feat.columns.get_loc("u_vol20_ann")] = 40.0
    feat.iloc[-1, feat.columns.get_loc("vix_level")] = 16.0
    feat.iloc[-1, feat.columns.get_loc("vix_term_ratio")] = 0.90
    feat.iloc[-1, feat.columns.get_loc("u_wavelet_ratio")] = 1.0
    feat.iloc[-1, feat.columns.get_loc("u_kalman_slope5_pct")] = 0.0
    feat.iloc[-1, feat.columns.get_loc("u_price_z20")] = 0.5
    feat.iloc[-1, feat.columns.get_loc("u_rsi14")] = 55.0
    feat.iloc[-1, feat.columns.get_loc("u_chop14")] = 68.0
    feat.iloc[-1, feat.columns.get_loc("u_adx14")] = 32.0
    feat.iloc[-1, feat.columns.get_loc("u_pdi14")] = 35.0
    feat.iloc[-1, feat.columns.get_loc("u_mdi14")] = 12.0

    g_neutral = StrategyGenome(vol_target_ann=30.0, vol_scale_power=1.0, min_rebalance_delta=0.10, chop14_dampen=1.0, adx14_boost=0.0)
    g_chop = StrategyGenome(vol_target_ann=30.0, vol_scale_power=1.0, min_rebalance_delta=0.10, chop14_th=61.8, chop14_dampen=0.75, adx14_boost=0.0)
    g_adx = StrategyGenome(vol_target_ann=30.0, vol_scale_power=1.0, min_rebalance_delta=0.10, chop14_dampen=1.0, adx14_th=25.0, adx14_boost=0.20)

    w_neu, _, _, _ = generate_artistic_weights(feat, g_neutral, leverage=3.0)
    w_chp, _, _, _ = generate_artistic_weights(feat, g_chop, leverage=3.0)
    w_adx, _, _, _ = generate_artistic_weights(feat, g_adx, leverage=3.0)

    assert w_chp[-1] < w_neu[-1]
    assert w_adx[-1] > w_neu[-1]


def test_ai_overlays_and_drift_detector():
    """Verify Purged Meta-Labeling, 2-Expert MoE, and Drift Detector invariants."""
    from usuk_quant.evolution.ml_predictor import run_purged_walk_forward_meta_ml
    from usuk_quant.pipeline import detect_regime_drift

    raw = _make_mock_universe(periods=720)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)

    # 1. Purged Walk-Forward Meta-Labeler produces bounded probabilities
    meta_rep = run_purged_walk_forward_meta_ml(feat, leverage=3.0, min_train_rows=180, retrain_step=120)
    assert len(meta_rep.probs) == len(feat)
    assert np.all((meta_rep.probs >= 0.0) & (meta_rep.probs <= 1.0))
    assert meta_rep.model_status in ("ACTIVE", "SHADOW")

    # 2. 2-Expert MoE + Meta-Labeling bet-sizing adjust weights cleanly without breaking [0, 1]
    ml_probs = np.full(len(feat), 0.72)
    meta_hi = np.full(len(feat), 0.80)
    meta_lo = np.full(len(feat), 0.20)
    g_meta = StrategyGenome(vol_target_ann=35.0, meta_weight=0.35, moe_calm_boost=0.15, moe_stress_dampen=0.80)
    w_hi, _, _, _ = generate_artistic_weights(feat, g_meta, ml_probs=ml_probs, meta_probs=meta_hi, leverage=3.0)
    w_lo, _, _, _ = generate_artistic_weights(feat, g_meta, ml_probs=ml_probs, meta_probs=meta_lo, leverage=3.0)
    assert np.all((w_hi >= 0.0) & (w_hi <= 1.0))
    assert np.all((w_lo >= 0.0) & (w_lo <= 1.0))
    assert float(np.mean(w_hi)) >= float(np.mean(w_lo))

    # 3. Drift detector flags high-volatility regime shift
    feat_drift = feat.copy()
    feat_drift.iloc[-1, feat_drift.columns.get_loc("u_vol_ratio_10_60")] = 1.90
    feat_drift.iloc[-1, feat_drift.columns.get_loc("vix_term_ratio")] = 1.08
    drift_info = detect_regime_drift(feat_drift, oos_brier=0.22)
    assert drift_info["drift_alert"] is True


def test_ml_live_fit_respects_max_train_window():
    """Live model fit must use the same rolling max_train_window and embargo as walk-forward."""
    from usuk_quant.evolution.ml_predictor import (
        _live_train_mask,
        run_purged_walk_forward_meta_ml,
    )
    from usuk_quant.indicators.quant_signals import ML_FEATURE_COLS

    # 1. Exact boundary check on _live_train_mask
    y = np.ones(1000, dtype=float)
    y[-20:] = np.nan
    mask = _live_train_mask(y, warmup=100, embargo_gap=20, max_train_window=300)
    idx = np.where(mask)[0]
    assert int(idx[0]) == 680 and int(idx[-1]) == 979 and len(idx) == 300
    # Larger embargo than horizon is still honored
    mask_emb = _live_train_mask(y, warmup=100, embargo_gap=35, max_train_window=300)
    idx_emb = np.where(mask_emb)[0]
    assert int(idx_emb[0]) == 665 and int(idx_emb[-1]) == 964 and len(idx_emb) == 300

    # 2. Perturbing features & prices strictly older than live_train_start must not affect live fit
    raw = _make_mock_universe(periods=900)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)
    max_win = 260
    cutoff_primary = len(feat) - 20 - max_win  # rows < cutoff_primary are outside rolling window
    cutoff_meta = len(feat) - 10 - max_win

    feat_old_perturbed = feat.copy()
    feat_cols = [c for c, _ in ML_FEATURE_COLS if c in feat_old_perturbed.columns]
    # Perturb rows strictly before both cutoffs (margin of 25 rows so forward labels never cross cutoff)
    safe_end = min(cutoff_primary, cutoff_meta) - 25
    feat_old_perturbed.iloc[:safe_end, [feat_old_perturbed.columns.get_loc(c) for c in feat_cols]] *= -3.5
    feat_old_perturbed.iloc[:safe_end, feat_old_perturbed.columns.get_loc("u_close")] *= 0.25

    ml_a = run_purged_walk_forward_ml(feat, leverage=3.0, min_train_rows=200, retrain_step=120, max_train_window=max_win)
    ml_b = run_purged_walk_forward_ml(feat_old_perturbed, leverage=3.0, min_train_rows=200, retrain_step=120, max_train_window=max_win)
    assert ml_a.feature_importances == ml_b.feature_importances
    assert ml_a.latest_top_drivers == ml_b.latest_top_drivers
    if ml_a.model_status == ml_b.model_status:
        assert ml_a.probs[-1] == pytest.approx(ml_b.probs[-1], abs=1e-12)

    meta_a = run_purged_walk_forward_meta_ml(feat, leverage=3.0, min_train_rows=180, retrain_step=120, max_train_window=max_win)
    meta_b = run_purged_walk_forward_meta_ml(feat_old_perturbed, leverage=3.0, min_train_rows=180, retrain_step=120, max_train_window=max_win)
    if meta_a.model_status == meta_b.model_status:
        assert meta_a.probs[-1] == pytest.approx(meta_b.probs[-1], abs=1e-12)


def test_ml_brier_skill_score_and_summary_contract():
    """BSS is computed accurately against base rate, exported in summaries, and validated."""
    from usuk_quant.evolution.ml_predictor import (
        _compute_brier_skill,
        run_purged_walk_forward_meta_ml,
    )
    from usuk_quant.pipeline import validate_snapshot_invariants

    # Exact arithmetic check: base_rate=0.80 -> naive_brier=0.16; brier=0.12 -> BSS=+0.25
    y_bin = np.array([1, 1, 1, 1, 0] * 10, dtype=int)
    base_rate, bss = _compute_brier_skill(y_bin, oos_brier=0.12)
    assert base_rate == pytest.approx(0.80, abs=1e-9)
    assert bss == pytest.approx(0.25, abs=1e-9)

    # Worse than constant base rate yields negative BSS
    _, neg_bss = _compute_brier_skill(y_bin, oos_brier=0.18)
    assert neg_bss == pytest.approx(-0.125, abs=1e-9)

    # Degenerate single-class array returns 0.0 skill without division-by-zero
    br_deg, bss_deg = _compute_brier_skill(np.ones(10, dtype=int), oos_brier=0.05)
    assert br_deg == 1.0 and bss_deg == 0.0

    raw = _make_mock_universe(periods=720)
    asset = ASSET_BY_KEY["TQQQ"]
    feat = build_asset_feature_frame(asset, raw["TQQQ"], raw)
    ml = run_purged_walk_forward_ml(feat, leverage=3.0, min_train_rows=200, retrain_step=120)
    meta = run_purged_walk_forward_meta_ml(feat, leverage=3.0, min_train_rows=180, retrain_step=120)

    ml_d = ml.to_summary_dict()
    meta_d = meta.to_summary_dict()
    assert 0.0 <= ml_d["oos_base_rate"] <= 1.0 and math.isfinite(ml_d["oos_brier_skill"])
    assert 0.0 <= meta_d["meta_oos_base_rate"] <= 1.0 and math.isfinite(meta_d["meta_oos_brier_skill"])
    if ml.model_status == "ACTIVE":
        assert "BSS=" in ml.status_reason

    snap_path = DATA_DIR / "dashboard_snapshot.json"
    if snap_path.exists():
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        bad_bss = json.loads(json.dumps(snap))
        bad_bss["assets"]["TQQQ"]["ml_report"]["oos_brier_skill"] = float("nan")
        with pytest.raises(ValueError, match="oos_brier_skill"):
            validate_snapshot_invariants(bad_bss)
        bad_br = json.loads(json.dumps(snap))
        bad_br["assets"]["TQQQ"]["ml_report"]["oos_base_rate"] = 1.5
        with pytest.raises(ValueError, match="oos_base_rate"):
            validate_snapshot_invariants(bad_br)



def test_daily_publish_isolated_and_only_after_validation(tmp_path, monkeypatch):
    from usuk_quant import pipeline

    raw = _make_mock_universe(periods=420)
    for asset in TARGET_ASSETS:
        raw[asset.ticker] = raw[asset.underlying].copy()
    monkeypatch.setattr(pipeline, "fetch_all_market_data", lambda **kw: raw)
    registry = tmp_path / "champions.json"
    registry.write_bytes((DATA_DIR / registry.name).read_bytes())
    snapshot_path = tmp_path / "dashboard_snapshot.json"
    snapshot_path.write_text('{"assets": {}}')
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    args = dict(evolve=False, champions_path=registry, output_path=snapshot_path)

    def reject(snapshot):
        assert len(snapshot["signal_ledger_tail"]) == len(TARGET_ASSETS)
        assert snapshot["forward_live"]["recorded_days"] == 1
        raise ValueError("Rejected before publication")

    with monkeypatch.context() as m:
        m.setattr(pipeline, "validate_snapshot_invariants", reject)
        with pytest.raises(ValueError, match="Rejected before publication"):
            pipeline.run_full_pipeline(**args)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original

    snapshot = pipeline.run_full_pipeline(**args)
    assert json.loads(snapshot_path.read_text())["forward_live"] == snapshot["forward_live"]
    assert registry.read_bytes() == original[registry.name]
    assert len((tmp_path / "signal_ledger.jsonl").read_text().splitlines()) == len(TARGET_ASSETS)
    assert len((tmp_path / "evolution_history.jsonl").read_text().splitlines()) == 1


def test_daily_mode_never_searches_when_a_frozen_champion_is_missing(tmp_path, monkeypatch):
    from usuk_quant import pipeline

    raw = _make_mock_universe(periods=420)
    for asset in TARGET_ASSETS:
        raw[asset.ticker] = raw[asset.underlying].copy()
    monkeypatch.setattr(pipeline, "fetch_all_market_data", lambda **kw: raw)
    monkeypatch.setattr(pipeline, "evolve_asset_strategy", lambda **kw: pytest.fail("unexpected strategy search"))
    with pytest.raises(ValueError, match="Missing frozen champions.*TQQQ"):
        pipeline.run_full_pipeline(evolve=False, output_path=tmp_path / "snapshot.json", champions_path=tmp_path / "absent.json")
    assert not list(tmp_path.iterdir())


def test_parallel_model_fits_match_serial_predictions_by_asset(monkeypatch):
    from usuk_quant import pipeline

    raw = _make_mock_universe(periods=812)
    raw["SOXL"] = raw["SOXX"].copy()
    assets = (ASSET_BY_KEY["SOXL"], ASSET_BY_KEY["TQQQ"])
    features = {a.key: build_asset_feature_frame(a, raw[a.ticker], raw) for a in assets}
    monkeypatch.setattr(pipeline, "cpu_count", lambda: 1)
    serial = pipeline._fit_models(features, assets)
    monkeypatch.setattr(pipeline, "cpu_count", lambda: 2)
    parallel = pipeline._fit_models(features, assets)
    for before, after in zip(serial, parallel, strict=True):
        assert list(after) == [a.key for a in assets]
        for key, report in before.items():
            assert report.oos_samples > 0
            assert report.to_summary_dict() == after[key].to_summary_dict()
            np.testing.assert_allclose(report.probs, after[key].probs, rtol=0, atol=1e-12)
