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
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution.genetic_evolver import (
    CHAMPIONS_PATH,
    evolve_asset_strategy,
    load_champions,
    proposed_champions,
)
from usuk_quant.evolution.ledger import fingerprint_frame, fingerprint_json, write_jsonl
from usuk_quant.evolution.research_memory import (
    RESEARCH_ARMS,
    RESEARCH_MEMORY_PATH,
    compute_deflated_calmar_hurdle,
    compute_genome_hash,
    load_research_memory,
    select_research_arm,
)
from usuk_quant.pipeline import DASHBOARD_SNAPSHOT_PATH, prepare_market, run_full_pipeline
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
    """Run off-hours research. With refresh_snapshot=False, keep promotions experimental."""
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
    market = prepare_market(fetch_all_market_data(force_refresh=force_refresh))
    feat_map = market.features
    ml_probs_map = {k: v.strategy_probs for k, v in market.primary.items()}
    meta_probs_map = {k: v.strategy_probs for k, v in market.meta.items()}
    inputs = {
        k: fingerprint_frame(frame.assign(primary=ml_probs_map[k], meta=meta_probs_map[k]))
        for k, frame in feat_map.items()
    }

    memory_rows = load_research_memory(memory_path)
    seen = {r["experiment_id"] for r in memory_rows if "experiment_id" in r and r["verdict"] != "PROPOSED"}
    registry = load_champions(champions_path)
    completed = 0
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

            prior = outcome.incumbent_oos_metrics
            candidate = outcome.challenger_oos_metrics
            chall_calmar = candidate["calmar"]
            calmar_delta = round(chall_calmar - prior["calmar"], 4)
            baseline = outcome.incumbent_genome.to_dict()
            challenger = outcome.challenger_genome.to_dict()
            evidence = {
                "asset_key": asset.key,
                "arm": arm_name,
                "input_sha256": inputs[asset.key],
                "oos_start": outcome.oos_split_date,
                "oos_end": feat_map[asset.key].index[-1].date().isoformat(),
                "one_way_cost_bps": asset.one_way_cost_bps,
                "incumbent_sha256": fingerprint_json(baseline),
                "challenger_sha256": fingerprint_json(challenger),
                "incumbent_metrics": prior,
                "challenger_metrics": candidate,
            }
            experiment_id = fingerprint_json(evidence)
            if experiment_id in seen:
                continue
            seen.add(experiment_id)
            verdict = outcome.promotion_verdict
            if not refresh_snapshot and verdict == "PROMOTED":
                verdict = "PROPOSED"
            rec = {
                **evidence,
                "experiment_id": experiment_id,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "round_index": r_idx + 1,
                "arm_label": RESEARCH_ARMS[arm_name]["label"],
                "arm_ucb_prior": arm_ucb,
                "seed": run_seed,
                "generations": generations,
                "population_size": population_size,
                "deflated_hurdle": deflated_hurdle,
                "oos_cagr_pct": candidate["cagr_pct"],
                "oos_mdd_pct": candidate["mdd_pct"],
                "oos_calmar": chall_calmar,
                "oos_calmar_delta": calmar_delta,
                "verdict": verdict,
                "reason": outcome.promotion_reason,
                "genome_hash": compute_genome_hash(challenger),
                "incumbent_genome": baseline,
                "changed_genes": {k: v for k, v in challenger.items() if v != baseline[k]},
            }
            memory_rows.append(rec)
            rec["next_arm"] = select_research_arm(asset.key, memory_rows)[0]
            round_logs.append(rec)

            if verdict == "PROMOTED":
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

        completed += 1
        if outcomes_this_round:
            registry = proposed_champions(registry, outcomes_this_round)

    # Refresh dashboard snapshot (daily mode reuses updated Champions cleanly and updates research_lab summary)
    if refresh_snapshot and completed:
        run_full_pipeline(
            evolve=False,
            force_refresh=force_refresh,
            market=market,
            staged_registry=registry,
            research_rows=memory_rows,
            output_path=snapshot_path,
            champions_path=champions_path,
        )
    if round_logs:
        write_jsonl(memory_path, memory_rows)

    return {
        "status": "COMPLETED",
        "market_clock": clock.to_dict(),
        "rounds_completed": completed,
        "experiments_logged": len(round_logs),
        "promotions": promotions,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
