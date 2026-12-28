"""End-to-end daily data, AI evolution, backtest, and dashboard snapshot orchestrator."""

from __future__ import annotations

import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn

from usuk_quant.config import DATA_DIR, EVOLUTION_POLICY, ROOT_DIR, TARGET_ASSETS, AssetSpec
from usuk_quant.data.fetcher import fetch_all_market_data
from usuk_quant.data.synthetic import build_all_extended_datasets
from usuk_quant.engine.backtester import BacktestResult, run_backtest
from usuk_quant.engine.genome import StrategyGenome, default_genome_for_leverage
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution.genetic_evolver import (
    CHAMPIONS_PATH,
    EvolutionOutcome,
    evolve_asset_strategy,
    load_champions,
    update_champion_registry,
)
from usuk_quant.evolution.ledger import (
    fingerprint_frame,
    fingerprint_json,
    record_daily_signals,
    record_evolution_run,
    source_revision,
)
from usuk_quant.evolution.ml_predictor import WalkForwardMLReport, run_purged_walk_forward_ml
from usuk_quant.indicators.quant_signals import (
    build_asset_feature_frame,
    compute_macro_indicators,
    compute_underlying_indicators,
)

DASHBOARD_SNAPSHOT_PATH = DATA_DIR / "dashboard_snapshot.json"


def _korean_action_badge(tag: str, weight_pct: float, prev_weight_pct: float) -> Tuple[str, str]:
    """Return (Korean UI Badge, severity class)."""
    if tag == "DIP_SNIPER_BUY":
        return "🎯 스나이퍼 저점매수", "buy"
    if tag == "DIP_SNIPER_HOLD":
        return "🎯 스나이퍼 반등보유", "buy"
    if tag == "EARLY_REVERSAL_BUY":
        return "⚡ 바닥전환 선제매수", "buy"
    if tag in ("STRONG_BUY", "TREND_ENTRY"):
        return "🚀 추세 매수진입", "buy"
    if tag == "SCALE_IN":
        return "📈 비중 확대", "buy"
    if tag == "EUPHORIA_TRIM":
        return "✂️ 과열 분할익절", "trim"
    if tag in ("VIX_TERM_BRAKE", "CHOP_DAMPEN", "SCALE_OUT", "VOL_EXP_BRAKE", "RATE_SHOCK_TRIM"):
        return "🛡️ 변동성·금리 감속", "trim"
    if tag in ("ATR_TRAIL_EXIT", "VIX_PANIC_EXIT", "TREND_EXIT", "FAST_CRASH_SHIELD"):
        return "🚨 전량 매도·방어", "sell"
    if tag in ("STOPLOSS_GUARD_PAUSE", "POST_STOP_WAIT"):
        return "🧊 방어 후 안정대기", "cash"
    if weight_pct <= 1.0:
        return "💵 현금 방어 (BIL)", "cash"
    if weight_pct >= 80.0:
        return "🟢 강세 추세보유", "hold"
    return "🟡 부분 비중보유", "hold"


def _serialize_backtest(
    res: BacktestResult,
    feat_slice: pd.DataFrame,
    max_chart_points: int = 380,
) -> Dict[str, Any]:
    """Compact JSON serialization of backtest curves, markers, trades, and stress breakdown."""
    n = len(res.equity_curve)
    step = max(1, n // max_chart_points)
    idx_sample = list(range(0, n, step))
    if n > 0 and idx_sample[-1] != n - 1:
        idx_sample.append(n - 1)

    dates = [res.equity_curve.index[i].strftime("%Y-%m-%d") for i in idx_sample]
    closes = feat_slice["a_close"].to_numpy(dtype=float)

    # Extract buy/sell/trim markers aligned to chart dates (capped to most significant recent 120 if huge)
    markers: List[Dict[str, Any]] = []
    for t in res.trades:
        markers.append(
            {
                "date": t["date"],
                "side": t["side"],
                "tag": t["tag"],
                "price": t["price"],
                "new_weight": t["new_weight"],
                "pnl_pct": t["pnl_pct"],
                "reason": t["reason"],
            }
        )

    return {
        "start_date": res.equity_curve.index[0].strftime("%Y-%m-%d") if n > 0 else "",
        "end_date": res.equity_curve.index[-1].strftime("%Y-%m-%d") if n > 0 else "",
        "metrics": res.metrics,
        "stress_breakdown": res.stress_breakdown,
        "trades": res.trades[-120:][::-1],  # Most recent first for UI table
        "markers": markers[-160:],
        "series": {
            "dates": dates,
            "price": [round(float(closes[i]), 4) for i in idx_sample],
            "strategy": [round(float(res.equity_curve.iloc[i]), 4) for i in idx_sample],
            "buy_and_hold": [round(float(res.bh_curve.iloc[i]), 4) for i in idx_sample],
            "pure_cash": [round(float(res.pure_cash_curve.iloc[i]), 4) for i in idx_sample],
            "underlying": [round(float(res.underlying_curve.iloc[i]), 4) for i in idx_sample],
            "drawdown": [round(float(res.drawdown_curve.iloc[i]), 2) for i in idx_sample],
            "bh_drawdown": [round(float(res.bh_drawdown_curve.iloc[i]), 2) for i in idx_sample],
            "weight": [round(float(res.weights[i] * 100.0), 1) for i in idx_sample],
            "is_synthetic": [bool(feat_slice["is_synthetic"].iloc[i]) for i in idx_sample],
        },
    }


def _build_live_signal(
    asset: AssetSpec,
    feat: pd.DataFrame,
    res: BacktestResult,
    ml_report: WalkForwardMLReport,
    genome: StrategyGenome,
) -> Dict[str, Any]:
    last = feat.iloc[-1]
    prev_c = float(feat["a_close"].iloc[-2]) if len(feat) >= 2 else float(last["a_close"])
    cur_c = float(last["a_close"])
    day_chg = ((cur_c / max(1e-9, prev_c)) - 1.0) * 100.0

    w_now = round(float(res.weights[-1] * 100.0), 1)
    w_prev = round(float(res.weights[-2] * 100.0), 1) if len(res.weights) >= 2 else 0.0
    tag = res.action_tags[-1]
    reason = res.reasons[-1]
    badge, severity = _korean_action_badge(tag, w_now, w_prev)

    stop_p = float(res.stop_prices[-1]) if np.isfinite(res.stop_prices[-1]) else None
    stop_dist = round(((stop_p / cur_c) - 1.0) * 100.0, 2) if (stop_p and cur_c > 0) else None

    return {
        "asset_key": asset.key,
        "ticker": asset.ticker,
        "market": asset.market,
        "date": feat.index[-1].strftime("%Y-%m-%d"),
        "close": round(cur_c, 4),
        "day_change_pct": round(day_chg, 2),
        "action_badge": badge,
        "action_severity": severity,
        "action_tag": tag,
        "target_weight_pct": w_now,
        "prev_weight_pct": w_prev,
        "delta_weight_pct": round(w_now - w_prev, 1),
        "cash_weight_pct": round(max(0.0, 100.0 - w_now), 1),
        "regime": str(last["regime"]),
        "ai_win_prob_pct": round(ml_report.latest_prob_pct, 1),
        "ai_status": ml_report.model_status,
        "stop_price": round(stop_p, 4) if stop_p else None,
        "stop_distance_pct": stop_dist,
        "reason": reason,
        "tradingview_core": {
            "underlying": asset.underlying,
            "use_prior_us_session": asset.us_signal_lag_days > 0,
            "sma_anchor": genome.sma_anchor,
            "trend_entry_buf_pct": genome.trend_entry_buf_pct,
            "trend_exit_buf_pct": genome.trend_exit_buf_pct,
            "vol_target_ann": genome.vol_target_ann,
            "vol_scale_power": genome.vol_scale_power,
            "scope": "trend_volatility_core_proxy_only",
        },
        "indicators": {
            "u_dist_sma200_pct": round(float(last["u_dist_sma200_pct"]), 2),
            "u_dist_sma150_pct": round(float(last["u_dist_sma150_pct"]), 2),
            "u_dist_sma50_pct": round(float(last["u_dist_sma50_pct"]), 2),
            "u_dist_sma220_pct": round(float(last["u_dist_sma220_pct"]), 2),
            "u_vol20_ann": round(float(last["u_vol20_ann"]), 1),
            "vix_level": round(float(last["vix_level"]), 2),
            "vix_term_ratio": round(float(last["vix_term_ratio"]), 3),
            "u_wavelet_ratio": round(float(last["u_wavelet_ratio"]), 2),
            "u_sqz_ratio": round(float(last["u_sqz_ratio"]), 2),
            "u_sqz_mom_pct": round(float(last["u_sqz_mom_pct"]), 2),
            "u_kalman_slope5_pct": round(float(last["u_kalman_slope5_pct"]), 2),
            "u_rsi2": round(float(last["u_rsi2"]), 1),
            "u_rsi14": round(float(last["u_rsi14"]), 1),
            "u_price_z20": round(float(last["u_price_z20"]), 2),
            "a_atr20_pct": round(float(last["a_atr20_pct"]), 2),
            "tnx_level": round(float(last["tnx_level"]), 2),
        },
    }


def run_full_pipeline(
    evolve: bool = True,
    force_refresh: bool = False,
    generations: int = EVOLUTION_POLICY["ga_generations"],
    population_size: int = EVOLUTION_POLICY["ga_population"],
    output_path: Path = DASHBOARD_SNAPSHOT_PATH,
    champions_path: Path = CHAMPIONS_PATH,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute full US+UK data fetch, feature engineering, Walk-Forward AI, evolution, and snapshot build."""
    raw_data = fetch_all_market_data(force_refresh=force_refresh)
    extended_map, calib_map = build_all_extended_datasets(raw_data, TARGET_ASSETS)
    macro_df = compute_macro_indicators(raw_data)
    underlying_indicators = {
        ticker: compute_underlying_indicators(raw_data[ticker], prefix="u_")
        for ticker in dict.fromkeys(asset.underlying for asset in TARGET_ASSETS)
    }

    registry = load_champions(champions_path)
    features_by_key: Dict[str, pd.DataFrame] = {}
    ml_by_key: Dict[str, WalkForwardMLReport] = {}
    outcomes_by_key: Dict[str, EvolutionOutcome] = {}
    extended_results: Dict[str, BacktestResult] = {}
    actual_results: Dict[str, BacktestResult] = {}

    assets_payload: Dict[str, Dict[str, Any]] = {}
    today_signals: List[Dict[str, Any]] = []

    for asset in TARGET_ASSETS:
        ext_df = extended_map[asset.key]
        feat = build_asset_feature_frame(
            asset,
            ext_df,
            raw_data,
            macro_df=macro_df,
            underlying_indicators=underlying_indicators[asset.underlying],
        )
        features_by_key[asset.key] = feat

        # 1. Purged Walk-Forward Calibrated 3-Model ML Ensemble
        ml_report = run_purged_walk_forward_ml(feat, leverage=asset.leverage)
        ml_by_key[asset.key] = ml_report
        ml_probs = ml_report.probs if ml_report.model_status == "ACTIVE" else None

        # 2. Load incumbent Champion genome (if any)
        inc_entry = registry.get(asset.key)
        incumbent = StrategyGenome.from_dict(inc_entry["genome"]) if (inc_entry and "genome" in inc_entry) else None

        # 3. Run Purged Walk-Forward Genetic Evolution or reuse incumbent Champion
        if evolve or incumbent is None:
            outcome = evolve_asset_strategy(
                feat=feat,
                asset=asset,
                ml_probs=ml_probs,
                incumbent=incumbent,
                population_size=population_size,
                generations=generations,
                seed=seed,
            )
            outcomes_by_key[asset.key] = outcome
            active_genome = outcome.champion_genome
        else:
            active_genome = incumbent
            # Evaluate incumbent on recent 30% OOS for transparent reporting
            n = len(feat)
            warmup = min(210, max(40, n // 8))
            oos_start = max(warmup + 250, n - max(120, int(round((n - warmup) * EVOLUTION_POLICY["wf_oos_ratio"]))))
            oos_start = min(oos_start, n - 60)
            oos_res = run_backtest(feat, asset, active_genome, ml_probs=ml_probs, start_idx=oos_start, end_idx=n)
            m = oos_res.metrics
            saved_curve = (inc_entry or {}).get("generation_curve") or []
            outcome = EvolutionOutcome(
                asset_key=asset.key,
                champion_genome=active_genome,
                challenger_genome=active_genome,
                promotion_verdict="KEPT_CHAMPION",
                promotion_reason="일간 시그널 업데이트 모드 (기존 검증 Champion 유지)",
                generation_count=len(saved_curve),
                generation_curve=saved_curve,
                oos_split_date=feat.index[oos_start].strftime("%Y-%m-%d"),
                champion_oos_metrics=m,
                challenger_oos_metrics=m,
                bh_oos_metrics={
                    "total_return_pct": m["bh_total_return_pct"],
                    "cagr_pct": m["bh_cagr_pct"],
                    "mdd_pct": m["bh_mdd_pct"],
                    "sharpe": m["bh_sharpe"],
                    "calmar": m["bh_calmar"],
                },
            )
            outcomes_by_key[asset.key] = outcome

        # 4. Run Full Extended Backtest (post-warmup 200d SMA stabilization)
        warmup_idx = min(210, max(40, len(feat) // 8))
        ext_res = run_backtest(
            feat=feat,
            asset=asset,
            genome=active_genome,
            ml_probs=ml_probs,
            start_idx=warmup_idx,
            end_idx=len(feat),
            use_cash_yield=True,
            collect_details=True,
        )
        extended_results[asset.key] = ext_res

        # 5. Run 100% ACTUAL Exchange Listing Backtest (only real Yahoo Finance bars!)
        actual_mask = ~feat["is_synthetic"].to_numpy(dtype=bool)
        actual_indices = np.where(actual_mask)[0]
        actual_start_idx = max(int(actual_indices[0]), warmup_idx if asset.market == "US" else int(actual_indices[0]))
        act_res = run_backtest(
            feat=feat,
            asset=asset,
            genome=active_genome,
            ml_probs=ml_probs,
            start_idx=actual_start_idx,
            end_idx=len(feat),
            use_cash_yield=True,
            collect_details=True,
        )
        actual_results[asset.key] = act_res

        # 6. Build Live Action Signal for Today
        live_sig = _build_live_signal(asset, feat, ext_res, ml_report, active_genome)
        today_signals.append(live_sig)

        assets_payload[asset.key] = {
            "spec": asset.to_dict(),
            "synthetic_calibration": calib_map[asset.key].to_dict(),
            "live_signal": live_sig,
            "actual_backtest": _serialize_backtest(act_res, feat.iloc[actual_start_idx:]),
            "extended_backtest": _serialize_backtest(ext_res, feat.iloc[warmup_idx:]),
            "ml_report": ml_report.to_summary_dict(),
            "evolution": outcome.to_dict(),
        }

    # Update persistent Champion registry & audit logs
    updated_reg = update_champion_registry(outcomes_by_key, path=champions_path)
    for key in assets_payload:
        assets_payload[key]["evolution"]["champion_version"] = int((updated_reg.get(key) or {}).get("version", 1))

    # Build Cross-Market Multi-Asset Portfolios
    us_assets = [a for a in TARGET_ASSETS if a.market == "US"]
    uk_assets = [a for a in TARGET_ASSETS if a.market == "UK"]
    cash_df = raw_data["BIL"]

    portfolios = {
        "master_us_uk": build_multi_asset_portfolio(
            name="US+UK 통합 AI 로테이션 포트폴리오",
            description="미국(TQQQ·SOXL) + 영국(QQQ5·SOXL4x·SMH3) 5종목 역레버리지 리스크패리티 × 모멘텀 AI 동적 배분 (위험 시 BIL 현금 파킹)",
            asset_specs=TARGET_ASSETS,
            results_by_key=extended_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
        ),
        "us_core": build_multi_asset_portfolio(
            name="미국장 핵심 3x 포트폴리오 (TQQQ + SOXL)",
            description="나스닥 3배(TQQQ) + 반도체 3배(SOXL) 실거래 16년 AI 동적 로테이션",
            asset_specs=us_assets,
            results_by_key=actual_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
        ),
        "uk_turbo_actual": build_multi_asset_portfolio(
            name="영국장 터보 실거래 포트폴리오 (QQQ5 + SOXL4x + SMH3)",
            description="런던거래소(LSE) 상장 3x~5x 초고배율 ETP 실거래 구간 100% 무누수 시차 반영 로테이션",
            asset_specs=uk_assets,
            results_by_key=actual_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
        ),
        "uk_turbo_extended": build_multi_asset_portfolio(
            name="영국장 터보 16년 확장 포트폴리오 (2010–2026)",
            description="영국 LSE 3x~5x ETP 합성·실거래 연결 16년 전 구간 스트레스 테스트 로테이션",
            asset_specs=uk_assets,
            results_by_key=extended_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
        ),
    }

    # Latest macro pulse for header
    last_mac = macro_df.iloc[-1]
    last_qqq = raw_data["QQQ"].iloc[-1]
    last_soxx = raw_data["SOXX"].iloc[-1]
    market_date = max(s["date"] for s in today_signals)

    ledger_rows = record_daily_signals(today_signals)
    asset_audit: Dict[str, Dict[str, Any]] = {}
    for asset in TARGET_ASSETS:
        feat = features_by_key[asset.key]
        outcome = outcomes_by_key[asset.key]
        actual_dates = feat.index[~feat["is_synthetic"].to_numpy(dtype=bool)]
        oos_start_idx = int(feat.index.searchsorted(pd.Timestamp(outcome.oos_split_date), side="left"))
        actual_start = actual_dates[0].strftime("%Y-%m-%d") if len(actual_dates) else None
        actual_end = actual_dates[-1].strftime("%Y-%m-%d") if len(actual_dates) else None
        champion_genome = outcome.champion_genome.to_dict()
        challenger_genome = outcome.challenger_genome.to_dict()
        asset_audit[asset.key] = {
            "data": {
                "feature_sha256": fingerprint_frame(feat),
                "rows": int(len(feat)),
                "start_date": feat.index[0].strftime("%Y-%m-%d"),
                "end_date": feat.index[-1].strftime("%Y-%m-%d"),
                "actual_rows": int(len(actual_dates)),
                "actual_start_date": actual_start,
                "actual_end_date": actual_end,
            },
            "oos": {
                "split_date": outcome.oos_split_date,
                "end_date": feat.index[-1].strftime("%Y-%m-%d"),
                "rows": max(0, len(feat) - oos_start_idx),
                "promotion_verdict": outcome.promotion_verdict,
                "promotion_reason": outcome.promotion_reason,
                "generation_count": outcome.generation_count,
                "champion_genome_sha256": fingerprint_json(champion_genome),
                "challenger_genome_sha256": fingerprint_json(challenger_genome),
                "champion_genome": champion_genome,
                "challenger_genome": challenger_genome,
                "champion_metrics": outcome.champion_oos_metrics,
                "challenger_metrics": outcome.challenger_oos_metrics,
                "buy_and_hold_metrics": outcome.bh_oos_metrics,
            },
        }
    run_config = {
        "mode": "EVOLVE" if evolve else "DAILY_SIGNAL",
        "force_refresh": bool(force_refresh),
        "generations": int(generations),
        "population_size": int(population_size),
        "seed": int(seed),
        "wf_oos_ratio": float(EVOLUTION_POLICY["wf_oos_ratio"]),
        "target_assets": [asset.key for asset in TARGET_ASSETS],
        "cash_yield_enabled": True,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    evo_summary = {
        "market_date": market_date,
        "mode": "EVOLVE" if evolve else "DAILY_SIGNAL",
        "verdicts": {k: v.promotion_verdict for k, v in outcomes_by_key.items()},
        "avg_oos_cagr_pct": round(
            float(np.mean([v.champion_oos_metrics["cagr_pct"] for v in outcomes_by_key.values()])), 2
        ),
        "avg_bh_oos_cagr_pct": round(
            float(np.mean([v.bh_oos_metrics["cagr_pct"] for v in outcomes_by_key.values()])), 2
        ),
        "avg_oos_mdd_pct": round(
            float(np.mean([v.champion_oos_metrics["mdd_pct"] for v in outcomes_by_key.values()])), 2
        ),
        "run_config": run_config,
        "source_revision": source_revision(ROOT_DIR),
        "assets": asset_audit,
    }
    evo_summary["experiment_fingerprint"] = fingerprint_json(evo_summary)
    evo_history = record_evolution_run(evo_summary)

    snapshot = {
        "schema_version": "1.0.0",
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "market_date": market_date,
            "evolution_mode": "EVOLVE" if evolve else "DAILY_SIGNAL",
            "asset_order": [a.key for a in TARGET_ASSETS],
            "macro_pulse": {
                "date": macro_df.index[-1].strftime("%Y-%m-%d"),
                "vix": round(float(last_mac["vix_level"]), 2),
                "vix_term_ratio": round(float(last_mac["vix_term_ratio"]), 3),
                "tnx_10y": round(float(last_mac["tnx_level"]), 2),
                "spy_dist200_pct": round(float(last_mac["spy_dist200_pct"]), 2),
                "qqq_close": round(float(last_qqq["close"]), 2),
                "soxx_close": round(float(last_soxx["close"]), 2),
            },
        },
        "assets": assets_payload,
        "portfolios": portfolios,
        # The append-only audit log retains per-asset genomes and data fingerprints;
        # keep the dashboard's compact history to summary fields only.
        "evolution_history": [
            {key: value for key, value in row.items() if key != "assets"}
            for row in evo_history[-30:][::-1]
        ],
        "signal_ledger_tail": ledger_rows[-50:][::-1],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    return snapshot
