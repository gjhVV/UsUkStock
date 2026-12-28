#!/usr/bin/env python3
"""Select a SOXL.L volatility setting in-sample and report untouched live OOS.

The experiment leaves the champion registry untouched. It selects among a small,
predeclared volatility-target grid using only the first 70% of SOXL.L live bars,
then compares the winner with the incumbent on the remaining 30% and in the
corresponding ``uk_turbo_actual`` portfolio.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from usuk_quant.config import DATA_DIR, ROOT_DIR, TARGET_ASSETS
from usuk_quant.data.fetcher import fetch_all_market_data
from usuk_quant.data.synthetic import build_all_extended_datasets
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution.genetic_evolver import load_champions
from usuk_quant.evolution.ledger import fingerprint_frame, fingerprint_json, source_revision
from usuk_quant.evolution.ml_predictor import run_purged_walk_forward_ml
from usuk_quant.indicators.quant_signals import (
    build_asset_feature_frame,
    compute_macro_indicators,
    compute_underlying_indicators,
)

ASSET_KEY = "SOXL4_L"
VOL_TARGET_GRID = (20.0, 24.0, 28.0, 32.0, 36.0)


def _actual_start(feat) -> int:
    indices = np.flatnonzero(~feat["is_synthetic"].to_numpy(dtype=bool))
    if len(indices) == 0:
        raise RuntimeError("SOXL.L has no live exchange bars in the fetched data")
    return int(indices[0])


def _metrics(result) -> dict[str, Any]:
    keys = ("total_return_pct", "cagr_pct", "alpha_cagr_pct", "mdd_pct", "sharpe", "calmar", "bh_calmar", "trade_count")
    return {key: result.metrics[key] for key in keys}


def run_experiment(output_path: Path) -> dict[str, Any]:
    raw = fetch_all_market_data()
    extended, _ = build_all_extended_datasets(raw, TARGET_ASSETS)
    macro = compute_macro_indicators(raw)
    underlying_indicators = {
        ticker: compute_underlying_indicators(raw[ticker], prefix="u_")
        for ticker in dict.fromkeys(asset.underlying for asset in TARGET_ASSETS)
    }
    champions = load_champions()
    by_asset = {asset.key: asset for asset in TARGET_ASSETS}
    if ASSET_KEY not in champions or "genome" not in champions[ASSET_KEY]:
        raise RuntimeError(f"No incumbent champion genome found for {ASSET_KEY}")

    features = {}
    probabilities = {}
    for asset in TARGET_ASSETS:
        feat = build_asset_feature_frame(
            asset,
            extended[asset.key],
            raw,
            macro_df=macro,
            underlying_indicators=underlying_indicators[asset.underlying],
        )
        report = run_purged_walk_forward_ml(feat, leverage=asset.leverage)
        features[asset.key] = feat
        probabilities[asset.key] = report.probs if report.model_status == "ACTIVE" else None

    target = by_asset[ASSET_KEY]
    target_feat = features[ASSET_KEY]
    live_start = _actual_start(target_feat)
    live_days = len(target_feat) - live_start
    if live_days < 120:
        raise RuntimeError(f"Only {live_days} live SOXL.L bars; at least 120 are required")
    split_idx = live_start + int(round(live_days * 0.70))
    incumbent = StrategyGenome.from_dict(champions[ASSET_KEY]["genome"])
    ml_probs = probabilities[ASSET_KEY]

    # Candidate choice is restricted to the predeclared grid and the live in-sample slice.
    in_sample = []
    for vol_target in VOL_TARGET_GRID:
        candidate = StrategyGenome.from_dict({**incumbent.to_dict(), "vol_target_ann": vol_target})
        result = run_backtest(target_feat, target, candidate, ml_probs=ml_probs, start_idx=live_start, end_idx=split_idx, collect_details=False)
        in_sample.append((float(result.metrics["calmar"]), float(result.metrics["cagr_pct"]), vol_target))
    _, _, selected_target = max(in_sample)
    challenger = StrategyGenome.from_dict({**incumbent.to_dict(), "vol_target_ann": selected_target})

    baseline_actual = {}
    challenger_actual = {}
    oos_start_date = target_feat.index[split_idx]
    for asset in TARGET_ASSETS:
        feat = features[asset.key]
        first_live = _actual_start(feat)
        start_idx = max(first_live, int(feat.index.searchsorted(oos_start_date)))
        genome = StrategyGenome.from_dict(champions[asset.key]["genome"])
        baseline_actual[asset.key] = run_backtest(feat, asset, genome, ml_probs=probabilities[asset.key], start_idx=start_idx, collect_details=False)
        if asset.key == ASSET_KEY:
            genome = challenger
        challenger_actual[asset.key] = run_backtest(feat, asset, genome, ml_probs=probabilities[asset.key], start_idx=start_idx, collect_details=False)

    cash = raw["BIL"]
    uk_assets = [asset for asset in TARGET_ASSETS if asset.market == "UK"]
    baseline_portfolio = build_multi_asset_portfolio("UK actual incumbent", "Incumbent live-only OOS", uk_assets, baseline_actual, features, cash)
    challenger_portfolio = build_multi_asset_portfolio("UK actual SOXL.L volatility ablation", "Selected SOXL.L live-only OOS candidate", uk_assets, challenger_actual, features, cash)
    baseline_asset = baseline_actual[ASSET_KEY]
    challenger_asset = challenger_actual[ASSET_KEY]
    metrics = {
        "asset": {
            "incumbent": _metrics(baseline_asset),
            "candidate": _metrics(challenger_asset),
            "oos_cagr_delta_pct": round(challenger_asset.metrics["cagr_pct"] - baseline_asset.metrics["cagr_pct"], 2),
            "oos_calmar_delta": round(challenger_asset.metrics["calmar"] - baseline_asset.metrics["calmar"], 3),
        },
        "uk_turbo_actual": {
            "incumbent": baseline_portfolio.get("metrics", {}),
            "candidate": challenger_portfolio.get("metrics", {}),
        },
    }
    portfolio_baseline_metrics = metrics["uk_turbo_actual"]["incumbent"]
    portfolio_candidate_metrics = metrics["uk_turbo_actual"]["candidate"]
    metrics["uk_turbo_actual"]["oos_cagr_delta_pct"] = round(portfolio_candidate_metrics.get("cagr_pct", 0.0) - portfolio_baseline_metrics.get("cagr_pct", 0.0), 2)
    metrics["uk_turbo_actual"]["oos_calmar_delta"] = round(portfolio_candidate_metrics.get("calmar", 0.0) - portfolio_baseline_metrics.get("calmar", 0.0), 3)
    promoted = (
        metrics["asset"]["oos_cagr_delta_pct"] > 0
        and metrics["asset"]["oos_calmar_delta"] > 0
        and challenger_asset.metrics["alpha_cagr_pct"] > 0
        and metrics["uk_turbo_actual"]["oos_cagr_delta_pct"] > 0
        and metrics["uk_turbo_actual"]["oos_calmar_delta"] > 0
    )
    result = {
        "experiment": "SOXL.L live-listing volatility-target ablation",
        "live_start": target_feat.index[live_start].strftime("%Y-%m-%d"),
        "oos_start": oos_start_date.strftime("%Y-%m-%d"),
        "oos_end": target_feat.index[-1].strftime("%Y-%m-%d"),
        "live_bars": live_days,
        "feature_sha256": fingerprint_frame(target_feat),
        "source_revision": source_revision(ROOT_DIR),
        "run_config": {
            "asset_key": ASSET_KEY,
            "split_fraction": 0.70,
            "candidate_metric_order": ["calmar", "cagr_pct"],
            "vol_target_grid": list(VOL_TARGET_GRID),
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
        },
        "in_sample_grid": [
            {"vol_target_ann": target, "calmar": round(calmar, 3), "cagr_pct": round(cagr, 2)}
            for calmar, cagr, target in sorted(in_sample, reverse=True)
        ],
        "incumbent_vol_target_ann": incumbent.vol_target_ann,
        "selected_vol_target_ann": selected_target,
        "incumbent_genome_sha256": fingerprint_json(incumbent.to_dict()),
        "candidate_genome_sha256": fingerprint_json(challenger.to_dict()),
        "oos": metrics,
        "promotion_recommendation": "PROMOTE_CANDIDATE" if promoted else "KEEP_INCUMBENT",
        "champion_registry_modified": False,
    }
    result["experiment_fingerprint"] = fingerprint_json(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "uk_alpha_ablation.json")
    args = parser.parse_args()
    result = run_experiment(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
