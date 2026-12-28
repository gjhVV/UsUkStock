"""Off-Hours & Weekend Autonomous Research Orchestrator (MarketClock × UCB1 × Deflated OOS).

Strict mutual exclusion with live trading:
- When US (NYSE/NASDAQ) or UK (LSE) regular market (including freeze buffer) is OPEN
  (`mode == "TRADE_ONLY"`), research IMMEDIATELY HALTS so 100% resources stay on live trading.
- When both markets are CLOSED (`mode == "RESEARCH_LOOP"` — weekday nights & weekends),
  executes UCB1-guided research rounds, logs every experiment to `data/research_memory.jsonl`,
  promotes only Challengers that beat the Deflated OOS Hurdle, and refreshes
  `data/dashboard_snapshot.json` atomically.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from usuk_quant.config import EVOLUTION_POLICY, TARGET_ASSETS
from usuk_quant.data.fetcher import fetch_all_market_data
from usuk_quant.data.synthetic import build_all_extended_datasets
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution.genetic_evolver import (
    CHAMPIONS_PATH,
    evolve_asset_strategy,
    load_champions,
    update_champion_registry,
)
from usuk_quant.evolution.ml_predictor import run_purged_walk_forward_meta_ml, run_purged_walk_forward_ml
from usuk_quant.evolution.research_memory import (
    RESEARCH_ARMS,
    RESEARCH_MEMORY_PATH,
    append_research_record,
    compute_deflated_calmar_hurdle,
    compute_genome_hash,
    load_research_memory,
    select_research_arm,
)
from usuk_quant.indicators.quant_signals import build_asset_feature_frame, compute_macro_indicators
from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH, run_full_pipeline
from usuk_quant.scheduler.market_clock import get_market_clock_status


def run_offhours_research_session(
    rounds: int = 2,
    generations: int = EVOLUTION_POLICY["ga_generations"],
    population_size: int = EVOLUTION_POLICY["ga_population"],
    force_refresh: bool = False,
    force_research: bool = False,
    now_utc: Optional[datetime] = None,
    champions_path: Path = CHAMPIONS_PATH,
    memory_path: Path = RESEARCH_MEMORY_PATH,
    snapshot_path: Path = DASHBOARD_SNAPSHOT_PATH,
    refresh_snapshot: bool = True,
) -> Dict[str, Any]:
    """Run autonomous off-hours research rounds guarded by MarketClock & Deflated OOS Hurdle."""
    clock = get_market_clock_status(now_utc=now_utc)
    if not clock.research_allowed and not force_research:
        return {
            "status": "SKIPPED_MARKET_OPEN",
            "market_clock": clock.to_dict(),
            "rounds_completed": 0,
            "promotions": [],
            "message": f"장중({clock.mode}) 감지 — 연구 엔진 자동 정지 ({clock.reason})",
        }

    t0 = time.monotonic()
    raw_data = fetch_all_market_data(force_refresh=force_refresh)
    extended_map, _ = build_all_extended_datasets(raw_data, TARGET_ASSETS)
    macro_df = compute_macro_indicators(raw_data)

    # Pre-build features and Walk-Forward ML once per session (reused across all research rounds)
    feat_map = {}
    ml_probs_map = {}
    meta_probs_map = {}
    for asset in TARGET_ASSETS:
        feat = build_asset_feature_frame(asset, extended_map[asset.key], raw_data, macro_df=macro_df)
        feat_map[asset.key] = feat
        ml_r = run_purged_walk_forward_ml(feat, leverage=asset.leverage)
        meta_r = run_purged_walk_forward_meta_ml(feat, leverage=asset.leverage)
        ml_probs_map[asset.key] = ml_r.probs if ml_r.model_status == "ACTIVE" else None
        meta_probs_map[asset.key] = meta_r.probs if meta_r.model_status == "ACTIVE" else None

    memory_rows = load_research_memory(memory_path)
    registry = load_champions(champions_path)
    round_logs: List[Dict[str, Any]] = []
    promotions: List[Dict[str, Any]] = []

    base_seed = int(datetime.now(timezone.utc).strftime("%y%m%d%H")) + len(memory_rows) * 17

    for r_idx in range(max(1, int(rounds))):
        # Re-check MarketClock before every round so research stops immediately if market opens!
        if not force_research and not get_market_clock_status().research_allowed:
            break

        outcomes_this_round = {}
        for a_idx, asset in enumerate(TARGET_ASSETS):
            inc_entry = registry.get(asset.key)
            incumbent = StrategyGenome.from_dict(inc_entry["genome"]) if (inc_entry and "genome" in inc_entry) else None

            asset_trials = sum(1 for row in memory_rows if row.get("asset_key") == asset.key)
            arm_name, focus_genes, arm_ucb = select_research_arm(asset.key, memory_rows)
            deflated_hurdle = compute_deflated_calmar_hurdle(asset_trials)
            run_seed = base_seed + r_idx * 97 + a_idx * 13

            outcome = evolve_asset_strategy(
                feat=feat_map[asset.key],
                asset=asset,
                ml_probs=ml_probs_map[asset.key],
                meta_probs=meta_probs_map[asset.key],
                incumbent=incumbent,
                population_size=population_size,
                generations=generations,
                seed=run_seed,
                focus_genes=focus_genes,
                min_calmar_delta_override=deflated_hurdle,
            )

            champ_calmar = float(outcome.champion_oos_metrics.get("calmar", 0.0))
            chall_calmar = float(outcome.challenger_oos_metrics.get("calmar", 0.0))
            # If promoted, champion_oos_metrics == challenger_oos_metrics; recover prior calmar from registry if available
            prev_calmar = float((inc_entry or {}).get("oos_metrics", {}).get("calmar", champ_calmar))
            calmar_delta = round(chall_calmar - prev_calmar, 4)

            rec = append_research_record(
                {
                    "round_index": r_idx + 1,
                    "asset_key": asset.key,
                    "arm": arm_name,
                    "arm_label": RESEARCH_ARMS[arm_name]["label"],
                    "arm_ucb_prior": arm_ucb,
                    "seed": run_seed,
                    "deflated_hurdle": deflated_hurdle,
                    "oos_cagr_pct": round(float(outcome.challenger_oos_metrics.get("cagr_pct", 0.0)), 2),
                    "oos_mdd_pct": round(float(outcome.challenger_oos_metrics.get("mdd_pct", 0.0)), 2),
                    "oos_calmar": round(chall_calmar, 3),
                    "oos_calmar_delta": calmar_delta,
                    "verdict": outcome.promotion_verdict,
                    "genome_hash": compute_genome_hash(outcome.challenger_genome.to_dict()),
                },
                path=memory_path,
            )
            memory_rows.append(rec)
            round_logs.append(rec)

            if outcome.promotion_verdict == "PROMOTED":
                outcomes_this_round[asset.key] = outcome
                promotions.append(
                    {
                        "asset_key": asset.key,
                        "arm": arm_name,
                        "oos_cagr_pct": outcome.challenger_oos_metrics.get("cagr_pct"),
                        "oos_calmar": chall_calmar,
                        "calmar_delta": calmar_delta,
                    }
                )

        if outcomes_this_round:
            registry = update_champion_registry(outcomes_this_round, path=champions_path)

    # Refresh dashboard snapshot (daily mode reuses updated Champions cleanly and updates research_lab summary)
    if refresh_snapshot:
        run_full_pipeline(
            evolve=False,
            force_refresh=False,
            output_path=snapshot_path,
            champions_path=champions_path,
        )

    return {
        "status": "COMPLETED",
        "market_clock": clock.to_dict(),
        "rounds_completed": rounds,
        "experiments_logged": len(round_logs),
        "promotions": promotions,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
