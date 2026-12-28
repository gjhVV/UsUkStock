#!/usr/bin/env python3
"""Read-only SOXL.L volatility study. Separate new selection, fixed replay and forward checks."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import sklearn

from usuk_quant.config import BENCHMARK_TICKERS, DATA_DIR, ROOT_DIR
from usuk_quant.data.fetcher import fetch_all_market_data
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution.genetic_evolver import load_champions
from usuk_quant.evolution.ledger import atomic_write, fingerprint_json, source_revision
from usuk_quant.evolution.uk_ablation import TARGET, UK_ASSETS, evaluate_window, fixed_comparison
from usuk_quant.pipeline import prepare_market

VOL_TARGET_GRID = (20.0, 24.0, 28.0, 32.0, 36.0)


def select_candidate(market) -> dict:
    registry = load_champions()
    controls = {
        a.key: {"version": registry[a.key]["version"], "genome": registry[a.key]["genome"],
                "one_way_cost_bps": a.one_way_cost_bps}
        for a in UK_ASSETS
    }
    key = TARGET.key
    feat = market.features[key]
    dates = feat.index[~feat.is_synthetic]
    if len(dates) < 120:
        raise ValueError("At least 120 actual SOXL.L bars are required")
    split = round(len(dates) * 0.70)
    start, stop = feat.index.get_indexer([dates[0], dates[split]])
    incumbent = controls[key]["genome"]
    primary = market.primary[key].strategy_probs
    meta = market.meta[key].strategy_probs
    grid = []
    for target in VOL_TARGET_GRID:
        candidate = StrategyGenome.from_dict({**incumbent, "vol_target_ann": target})
        result = run_backtest(feat, TARGET, candidate, ml_probs=primary, meta_probs=meta,
                              start_idx=start, end_idx=stop, collect_details=False)
        grid.append((result.metrics["calmar"], result.metrics["cagr_pct"], target))

    winner = StrategyGenome.from_dict({**incumbent, "vol_target_ann": max(grid)[2]})
    result = evaluate_window(market, controls, winner, dates[split:])
    return {
        **result, "mode": "SELECTION", "live_start": dates[0].date().isoformat(), "live_bars": len(dates),
        "controls": controls, "incumbent_genome_sha256": fingerprint_json(incumbent),
        "in_sample_grid": [
            {"vol_target_ann": target, "calmar": calmar, "cagr_pct": cagr}
            for calmar, cagr, target in sorted(grid, reverse=True)
        ],
        "promotion_recommendation": "PROMOTE_CANDIDATE" if result["gate_verdict"] == "PASS" else "KEEP_INCUMBENT",
    }


def run_experiment(output_path: Path, mode: str = "select", cache_only: bool = False) -> dict:
    benchmarks = [t for t in BENCHMARK_TICKERS if t not in ("SQQQ", "GLD")]
    raw = fetch_all_market_data([a.ticker for a in UK_ASSETS] + benchmarks, cache_only=cache_only)
    market = prepare_market(raw, UK_ASSETS)
    result = select_candidate(market) if mode == "select" else fixed_comparison(market, replay=mode == "replay")
    result["experiment"] = "SOXL.L volatility comparison"
    result["runtime"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__}
    result["experiment_fingerprint"] = fingerprint_json(result)
    result["source_revision"] = source_revision(ROOT_DIR)
    atomic_write(output_path, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("select", "replay", "forward"), default="select")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or DATA_DIR / ("uk_alpha_ablation.json" if args.mode == "select" else f"uk_{args.mode}.json")
    print(json.dumps(run_experiment(output, args.mode, args.cache_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
