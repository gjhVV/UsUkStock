"""End-to-end daily data, AI evolution, backtest, and dashboard snapshot orchestrator."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed, parallel_config

from usuk_quant.config import ASSET_BY_KEY, DATA_DIR, EVOLUTION_POLICY, TARGET_ASSETS, AssetSpec
from usuk_quant.data.fetcher import fetch_all_market_data
from usuk_quant.data.synthetic import build_all_extended_datasets
from usuk_quant.engine.backtester import BacktestResult, compute_trigger_quality_audit, run_backtest
from usuk_quant.engine.committee import build_committee_brief
from usuk_quant.engine.benchmarks import run_tqqq_benchmarks
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.engine.inverse_lane import run_separate_inverse_lane
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution.genetic_evolver import (
    CHAMPIONS_PATH,
    EvolutionOutcome,
    evolve_asset_strategy,
    load_champions,
    update_champion_registry,
)
from usuk_quant.evolution.ledger import (
    EVOLUTION_HISTORY_PATH,
    SIGNAL_LEDGER_PATH,
    record_daily_signals,
    record_evolution_run,
)
from usuk_quant.evolution.live_tracker import STANCE_LEDGER_PATH, evaluate_forward_live_track_record
from usuk_quant.evolution.ml_predictor import (
    MetaLabelReport,
    WalkForwardMLReport,
    run_purged_walk_forward_meta_ml,
    run_purged_walk_forward_ml,
)
from usuk_quant.evolution.research_memory import load_research_memory, summarize_research_memory
from usuk_quant.indicators.market_pulse import PULSE_LABELS
from usuk_quant.indicators.quant_signals import build_asset_feature_frame, compute_macro_indicators
from usuk_quant.scheduler.market_clock import get_market_clock_status

DASHBOARD_SNAPSHOT_PATH = DATA_DIR / "dashboard_snapshot.json"


def _korean_action_badge(tag: str, weight_pct: float, prev_weight_pct: float) -> Tuple[str, str]:
    """Return (Korean UI Badge, severity class)."""
    if tag == "DIP_SNIPER_BUY":
        return "🎯 스나이퍼 저점매수", "buy"
    if tag == "FEAR_SNIPER_BUY":
        return "😱 극단공포 반등매수", "buy"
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
    markers = [{"date": t["date"], "side": t["side"]} for t in res.trades]

    end_date = res.equity_curve.index[-1].strftime("%Y-%m-%d") if n > 0 else ""
    return {
        "start_date": res.equity_curve.index[0].strftime("%Y-%m-%d") if n > 0 else "",
        "end_date": end_date,
        "metrics": res.metrics,
        "stress_breakdown": res.stress_breakdown,
        "trigger_audit": compute_trigger_quality_audit(res.trades, as_of_date=end_date or None),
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
        },
    }


def _build_live_signal(
    asset: AssetSpec,
    feat: pd.DataFrame,
    res: BacktestResult,
    ml_report: WalkForwardMLReport,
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
        "committee": build_committee_brief(asset, last, w_now, ml_report.latest_prob_pct),
        "indicators": {
            "u_dist_sma200_pct": round(float(last["u_dist_sma200_pct"]), 2),
            "u_dist_sma50_pct": round(float(last["u_dist_sma50_pct"]), 2),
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


def detect_regime_drift(
    feat: pd.DataFrame,
    oos_brier: float,
) -> Dict[str, Any]:
    """Strategy 4: Detect volatility/term-structure regime shift or ML Brier drift."""
    last = feat.iloc[-1]
    vol_ratio = float(last.get("u_vol_ratio_10_60", 1.0))
    vix_term = float(last.get("vix_term_ratio", 0.95))
    reasons: List[str] = []
    if vol_ratio >= 1.55:
        reasons.append(f"단기변동성 팽창({vol_ratio:.2f}x)")
    if vix_term >= 1.03:
        reasons.append(f"VIX 백워데이션({vix_term:.2f})")
    if oos_brier >= 0.242:
        reasons.append(f"ML Brier 드리프트({oos_brier:.3f})")

    drift_alert = len(reasons) > 0
    return {
        "drift_alert": drift_alert,
        "status": "DRIFT_ALERT" if drift_alert else "NORMAL",
        "reasons": reasons,
    }


def _reject_stale_data(raw_data: Dict[str, pd.DataFrame], snapshot_path: Path) -> None:
    """Fail before anything is written if any asset's newest bar is older than its published signal."""
    if not snapshot_path.exists():
        return
    published = json.loads(snapshot_path.read_text(encoding="utf-8")).get("assets") or {}
    stale = []
    for asset in TARGET_ASSETS:
        newest = raw_data[asset.ticker].index[-1].strftime("%Y-%m-%d")
        live_date = ((published.get(asset.key) or {}).get("live_signal") or {}).get("date") or ""
        if newest < live_date:
            stale.append(f"{asset.ticker} {newest} < {live_date}")
    if stale:
        raise RuntimeError("Fetched data is older than the published snapshot: " + "; ".join(stale))


def _fit_models(
    features: Dict[str, pd.DataFrame], assets: Tuple[AssetSpec, ...]
) -> Tuple[Dict[str, WalkForwardMLReport], Dict[str, MetaLabelReport]]:
    """Fit independent models concurrently, keeping walk-forward folds chronological."""
    workers = min(4, cpu_count(), len(assets))
    with parallel_config(backend="loky", n_jobs=workers, inner_max_num_threads=1):
        reports = Parallel()(
            delayed(model)(features[asset.key], leverage=asset.leverage)
            for model in (run_purged_walk_forward_ml, run_purged_walk_forward_meta_ml)
            for asset in assets
        )
    keys = [asset.key for asset in assets]
    primary = dict(zip(keys, reports[:len(keys)], strict=True))
    meta = dict(zip(keys, reports[len(keys):], strict=True))
    return primary, meta


@contextmanager
def _staged_file(path: Path, *, copy_existing: bool = True):
    """Publish one complete file on successful exit, on the destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        if copy_existing and path.exists():
            copyfile(path, staged)
        yield staged
        staged.replace(path)


def run_full_pipeline(
    evolve: bool = True,
    force_refresh: bool = False,
    output_path: Path = DASHBOARD_SNAPSHOT_PATH,
    champions_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute full US+UK data fetch, feature engineering, Walk-Forward AI, evolution, and snapshot build."""
    raw_data = fetch_all_market_data(force_refresh=force_refresh)
    _reject_stale_data(raw_data, output_path)
    if champions_path is None:
        champions_path = output_path.with_name(CHAMPIONS_PATH.name)
    registry = load_champions(champions_path)
    if not evolve:
        missing = [a.key for a in TARGET_ASSETS if not registry.get(a.key, {}).get("genome")]
        if missing:
            raise ValueError(f"Missing frozen champions for daily mode: {', '.join(missing)}")

    extended_map, calib_map = build_all_extended_datasets(raw_data, TARGET_ASSETS)
    macro_df = compute_macro_indicators(raw_data)
    features_by_key = {
        a.key: build_asset_feature_frame(a, extended_map[a.key], raw_data, macro_df=macro_df)
        for a in TARGET_ASSETS
    }
    ml_by_key, meta_by_key = _fit_models(features_by_key, TARGET_ASSETS)
    drift_by_key: Dict[str, Dict[str, Any]] = {}
    outcomes_by_key: Dict[str, EvolutionOutcome] = {}
    extended_results: Dict[str, BacktestResult] = {}
    actual_results: Dict[str, BacktestResult] = {}

    assets_payload: Dict[str, Dict[str, Any]] = {}
    today_signals: List[Dict[str, Any]] = []

    for asset in TARGET_ASSETS:
        feat = features_by_key[asset.key]
        ml_report = ml_by_key[asset.key]
        meta_report = meta_by_key[asset.key]
        ml_probs = ml_report.probs if ml_report.model_status == "ACTIVE" else None
        meta_probs = meta_report.probs if meta_report.model_status == "ACTIVE" else None

        drift_info = detect_regime_drift(feat, oos_brier=ml_report.oos_brier)
        drift_by_key[asset.key] = drift_info

        # 2. Load incumbent Champion genome (if any)
        inc_entry = registry.get(asset.key)
        incumbent = StrategyGenome.from_dict(inc_entry["genome"]) if (inc_entry and "genome" in inc_entry) else None

        # 3. Run the fixed-grid search and promotion gate or reuse incumbent Champion
        if evolve:
            outcome = evolve_asset_strategy(
                feat=feat,
                asset=asset,
                ml_probs=ml_probs,
                meta_probs=meta_probs,
                incumbent=incumbent,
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
            oos_res = run_backtest(feat, asset, active_genome, ml_probs=ml_probs, meta_probs=meta_probs, start_idx=oos_start, end_idx=n)
            m = oos_res.metrics
            saved_curve = (inc_entry or {}).get("generation_curve") or []
            outcome = EvolutionOutcome(
                asset_key=asset.key,
                champion_genome=active_genome,
                challenger_genome=active_genome,
                promotion_verdict="KEPT_CHAMPION",
                promotion_reason="일간 시그널 업데이트 모드 (기존 검증 Champion 유지)",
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
                search_pbo=(inc_entry or {}).get("search_pbo"),
                beats_sma200=(inc_entry or {}).get("beats_sma200"),
            )
            outcomes_by_key[asset.key] = outcome

        # 4. Run Full Extended Backtest (post-warmup 200d SMA stabilization)
        warmup_idx = min(210, max(40, len(feat) // 8))
        ext_res = run_backtest(
            feat=feat,
            asset=asset,
            genome=active_genome,
            ml_probs=ml_probs,
            meta_probs=meta_probs,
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
            meta_probs=meta_probs,
            start_idx=actual_start_idx,
            end_idx=len(feat),
            use_cash_yield=True,
            collect_details=True,
        )
        actual_results[asset.key] = act_res

        # 6. Build Live Action Signal for Today
        live_sig = _build_live_signal(asset, feat, ext_res, ml_report)
        today_signals.append(live_sig)

        ml_summary = {**ml_report.to_summary_dict(), **meta_report.to_summary_dict(), "drift": drift_info}
        assets_payload[asset.key] = {
            "spec": asset.to_dict(),
            "synthetic_calibration": calib_map[asset.key].to_dict(),
            "live_signal": live_sig,
            "actual_backtest": _serialize_backtest(act_res, feat.iloc[actual_start_idx:]),
            "extended_backtest": _serialize_backtest(ext_res, feat.iloc[warmup_idx:]),
            "ml_report": ml_summary,
            "evolution": outcome.to_dict(),
        }

    # Build Cross-Market Multi-Asset Portfolios
    us_assets = [a for a in TARGET_ASSETS if a.market == "US"]
    uk_assets = [a for a in TARGET_ASSETS if a.market == "UK"]
    cash_df = raw_data["BIL"]
    gold_df = raw_data.get("GLD")

    portfolios = {
        "master_us_uk": build_multi_asset_portfolio(
            name="US+UK 통합 AI 로테이션 포트폴리오",
            description="미국(TQQQ·SOXL) + 영국(QQQ5·SOXL4x·SMH3) 5종목 역레버리지 리스크패리티 × 모멘텀 AI 동적 배분 (위험 시 BIL 현금 파킹)",
            asset_specs=TARGET_ASSETS,
            results_by_key=extended_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
        ),
        "all_weather_macro": build_multi_asset_portfolio(
            name="🌍 올웨더 매크로 분산 (US+UK 75% + 금 추세 GLD/BIL 25%)",
            description="비상관 매크로 분산(H-2026-09): 코어 레버리지 최대 75% + 잔여/위험회피 자금을 금 추세(GLD>SMA100 & ROC20>0) 또는 초단기국채(BIL)로 동적 방어",
            asset_specs=TARGET_ASSETS,
            results_by_key=extended_results,
            features_by_key=features_by_key,
            cash_df=cash_df,
            gold_df=gold_df,
            core_equity_cap=0.75,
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

    pulse_dual_int = int(round(float(last_mac.get("pulse_dual_state", 0.0))))
    pulse_label = PULSE_LABELS.get(pulse_dual_int, "UPTREND")

    # Separate Crisis-Only Inverse Hedge Lane (SQQQ, isolated from core long ledger)
    inverse_lane = run_separate_inverse_lane(raw_data, macro_df)

    # Cross-Asset Deterministic Trigger Quality Operations Report (all 5 assets)
    all_ext_trades: List[Dict[str, Any]] = []
    for res in extended_results.values():
        all_ext_trades.extend(res.trades)
    cross_audit = compute_trigger_quality_audit(all_ext_trades, as_of_date=market_date)
    ops_report = {
        "as_of": market_date,
        "total_closed_trades": cross_audit["total_closed"],
        "top_trusted_trigger": cross_audit["top_trusted_trigger"],
        "entry_triggers": cross_audit["entry_triggers"],
        "exit_triggers": cross_audit["exit_triggers"],
        "watch_triggers": [r for r in cross_audit["entry_triggers"] if r.get("trust_tier") == "WATCH"],
        "integrations": {
            "stance_protocol": "stance/1",
            "stance_url": "https://analysis.stocksimulation.kr/?tab=stance",
            "stance_symbols": ["TQQQ", "SOXL"],
            "telegram_brief_ready": True,
        },
    }

    # Yardsticks for the TQQQ champion on its own full and OOS windows
    tqqq_full = extended_results["TQQQ"]
    tqqq_cost = ASSET_BY_KEY["TQQQ"].one_way_cost_bps / 10000.0
    tqqq_feat = features_by_key["TQQQ"]
    benchmarks = {
        "as_of": tqqq_feat.index[-1].strftime("%Y-%m-%d"),
        "sma200_position": "TQQQ" if float(tqqq_feat["u_dist_sma200_pct"].iloc[-1]) > 0.0 else "CASH",
    }
    for span, start, champ in (
        ("full", tqqq_full.equity_curve.index[0], tqqq_full.metrics),
        ("oos", pd.Timestamp(outcomes_by_key["TQQQ"].oos_split_date), outcomes_by_key["TQQQ"].champion_oos_metrics),
    ):
        benchmarks[span] = {
            "start_date": start.strftime("%Y-%m-%d"),
            "champion": {k: champ[k] for k in ("total_return_pct", "cagr_pct", "mdd_pct", "sharpe")},
            **run_tqqq_benchmarks(tqqq_feat, start, tqqq_cost),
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
    }

    # Market clock and research archive
    clock_status = get_market_clock_status()
    research_rows = load_research_memory()
    research_lab = {
        "market_clock": clock_status.to_dict(),
        **summarize_research_memory(research_rows, [a.key for a in TARGET_ASSETS]),
    }

    snapshot = {
        "schema_version": "1.0.0",
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "market_date": market_date,
            "evolution_mode": "EVOLVE" if evolve else "DAILY_SIGNAL",
            "asset_order": [a.key for a in TARGET_ASSETS],
            "pipeline_health": {
                "all_assets_ok": len(assets_payload) == len(TARGET_ASSETS),
                "active_ml_count": sum(1 for r in ml_by_key.values() if r.model_status == "ACTIVE"),
                "meta_ml_active_count": sum(1 for r in meta_by_key.values() if r.model_status == "ACTIVE"),
                "drift_alert_count": sum(1 for d in drift_by_key.values() if d.get("drift_alert")),
                "avg_ml_auc": round(float(np.mean([r.oos_auc for r in ml_by_key.values()])), 3),
                "validated_at": datetime.now(timezone.utc).isoformat(),
            },
            "macro_pulse": {
                "date": macro_df.index[-1].strftime("%Y-%m-%d"),
                "vix": round(float(last_mac["vix_level"]), 2),
                "vix_term_ratio": round(float(last_mac["vix_term_ratio"]), 3),
                "tnx_10y": round(float(last_mac["tnx_level"]), 2),
                "fear_greed": round(float(last_mac.get("fear_greed_score", 50.0)), 1),
                "market_pulse_label": pulse_label,
                "pulse_dual_state": pulse_dual_int,
                "pulse_spy_dd": int(round(float(last_mac.get("pulse_spy_dd", 0.0)))),
                "pulse_qqq_dd": int(round(float(last_mac.get("pulse_qqq_dd", 0.0)))),
                "pulse_ftd_recent": bool(float(last_mac.get("pulse_ftd_recent", 0.0)) >= 1.0),
                "spy_dist200_pct": round(float(last_mac["spy_dist200_pct"]), 2),
                "qqq_close": round(float(last_qqq["close"]), 2),
                "soxx_close": round(float(last_soxx["close"]), 2),
            },
        },
        "assets": assets_payload,
        "portfolios": portfolios,
        "inverse_lane": inverse_lane,
        "ops_report": ops_report,
        "benchmarks": benchmarks,
        "research_lab": research_lab,
    }

    # Keep custom runs isolated. Validate all pending data before replacing any
    # published files, with the dashboard last. Daily scoring freezes the registry.
    with (
        _staged_file(output_path, copy_existing=False) as dashboard,
        _staged_file(output_path.with_name(SIGNAL_LEDGER_PATH.name)) as ledger,
        _staged_file(output_path.with_name(EVOLUTION_HISTORY_PATH.name)) as history,
        _staged_file(champions_path) if evolve else nullcontext() as champions,
    ):
        if champions is not None:
            registry = update_champion_registry(outcomes_by_key, path=champions)
        for key, payload in assets_payload.items():
            payload["evolution"]["champion_version"] = int(registry[key].get("version", 1))

        snapshot["signal_ledger_tail"] = record_daily_signals(today_signals, ledger)[-50:][::-1]
        snapshot["forward_live"] = evaluate_forward_live_track_record(
            raw_data, ledger, output_path.with_name(STANCE_LEDGER_PATH.name)
        )
        snapshot["evolution_history"] = record_evolution_run(evo_summary, history)[-30:][::-1]
        validate_snapshot_invariants(snapshot)
        with dashboard.open("w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    return snapshot


def validate_snapshot_invariants(snapshot: Dict[str, Any]) -> None:
    """DeepSeek-Harness-style runtime boundary check before publishing dashboard_snapshot.json."""
    violations: List[str] = []
    if snapshot.get("schema_version") != "1.0.0":
        violations.append(f"invalid schema_version: {snapshot.get('schema_version')}")

    expected = [a.key for a in TARGET_ASSETS]
    assets = snapshot.get("assets") or {}
    for key in expected:
        if key not in assets:
            violations.append(f"missing asset: {key}")
            continue
        a = assets[key]
        sig = a.get("live_signal") or {}
        w = sig.get("target_weight_pct")
        prob = sig.get("ai_win_prob_pct")
        if not isinstance(w, (int, float)) or not math.isfinite(w) or not (0.0 <= w <= 100.0):
            violations.append(f"{key}: invalid target_weight_pct={w}")
        if not isinstance(prob, (int, float)) or not math.isfinite(prob) or not (0.0 <= prob <= 100.0):
            violations.append(f"{key}: invalid ai_win_prob_pct={prob}")
        ml_rep = a.get("ml_report") or {}
        for fld in ("oos_brier_skill", "meta_oos_brier_skill"):
            if fld in ml_rep:
                val = ml_rep[fld]
                if not isinstance(val, (int, float)) or not math.isfinite(val):
                    violations.append(f"{key}.ml_report: invalid {fld}={val}")
        for fld in ("oos_base_rate", "meta_oos_base_rate"):
            if fld in ml_rep:
                val = ml_rep[fld]
                if not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                    violations.append(f"{key}.ml_report: invalid {fld}={val}")
        for span in ("actual_backtest", "extended_backtest"):
            alpha = ((a.get(span) or {}).get("metrics") or {}).get("alpha_cagr_pct")
            if not isinstance(alpha, (int, float)) or not math.isfinite(alpha):
                violations.append(f"{key}.{span}: invalid alpha_cagr_pct={alpha}")

    if violations:
        raise ValueError("Snapshot invariant check failed: " + "; ".join(violations))
