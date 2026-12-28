"""Compare SOXL.L settings without changing the active registry or using synthetic scoring bars."""

from __future__ import annotations

import json

import pandas as pd

from usuk_quant.config import ROOT_DIR, TARGET_ASSETS
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution.genetic_evolver import evaluate_promotion
from usuk_quant.evolution.ledger import fingerprint_frame, fingerprint_json

UK_ASSETS = tuple(a for a in TARGET_ASSETS if a.market == "UK")
TARGET = next(a for a in UK_ASSETS if a.key == "SOXL4_L")
PLAN = ROOT_DIR / "docs" / "experiments" / "soxl-followup-plan.json"


def _live_dates(feat):
    return feat.index[~feat["is_synthetic"].to_numpy(dtype=bool)]


def _compare(before: dict, after: dict) -> dict:
    return {
        "incumbent": before,
        "candidate": after,
        "oos_cagr_delta_pct": round(after["cagr_pct"] - before["cagr_pct"], 2),
        "oos_calmar_delta": round(after["calmar"] - before["calmar"], 3),
    }


def evaluate_window(market, controls: dict, candidate: StrategyGenome, dates: pd.DatetimeIndex) -> dict:
    """Run the two unchanged holdings once and the target twice over identical LSE dates."""
    if len(dates) < 20 or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Invalid UK comparison interval")
    baseline, inputs = {}, {}
    for asset in UK_ASSETS:
        k = asset.key
        feat = market.features[k]
        start = int(feat.index.searchsorted(dates[0]))
        stop = start + len(dates)
        window = feat.iloc[start:stop]
        if not window.index.equals(dates) or window.is_synthetic.any():
            raise ValueError(f"{k} requires matching actual exchange bars")
        if controls[k]["one_way_cost_bps"] != asset.one_way_cost_bps:
            raise ValueError(f"{k} cost policy changed")
        primary = market.primary[k].strategy_probs
        meta = market.meta[k].strategy_probs
        inputs[k] = fingerprint_frame(feat.iloc[:stop].assign(primary=primary[:stop], meta=meta[:stop]))
        kwargs = dict(ml_probs=primary, meta_probs=meta, start_idx=start, end_idx=stop, collect_details=k == TARGET.key)
        genome = StrategyGenome.from_dict(controls[k]["genome"])
        baseline[k] = run_backtest(feat, asset, genome, **kwargs)
        if k == TARGET.key:
            challenger = run_backtest(feat, asset, candidate, **kwargs)

    def portfolio(results):
        return build_multi_asset_portfolio(
            "UK", "Actual listings", UK_ASSETS, results, market.features, market.raw["BIL"],
        )["metrics"]

    before, after = baseline[TARGET.key].metrics, challenger.metrics
    portfolios = portfolio(baseline), portfolio({**baseline, TARGET.key: challenger})
    verdict, reason = evaluate_promotion(before, after, portfolios=portfolios)
    return {
        "oos_start": dates[0].date().isoformat(),
        "oos_end": dates[-1].date().isoformat(),
        "oos_bars": len(dates),
        "inputs_sha256": inputs,
        "incumbent_genome_sha256": fingerprint_json(controls[TARGET.key]["genome"]),
        "one_way_cost_bps": {a.key: a.one_way_cost_bps for a in UK_ASSETS},
        "controls_sha256": fingerprint_json(controls),
        "incumbent_vol_target_ann": controls[TARGET.key]["genome"]["vol_target_ann"],
        "selected_vol_target_ann": candidate.vol_target_ann,
        "candidate_genome_sha256": fingerprint_json(candidate.to_dict()),
        "oos": {"asset": _compare(before, after), "uk_turbo_actual": _compare(*portfolios)},
        "gate_verdict": "PASS" if verdict == "PROMOTED" else verdict,
        "gate_reason": reason,
        "champion_registry_modified": False,
    }


def fixed_comparison(market, *, replay: bool = False, plan_path=PLAN) -> dict:
    """Replay the old window or observe the first new window. Never search or promote."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    source = json.loads((plan_path.parent / plan["parent_report"]).read_text(encoding="utf-8"))
    if source.pop("experiment_fingerprint") != plan["parent_id"] or fingerprint_json(source) != plan["parent_id"]:
        raise ValueError("Original experiment fingerprint mismatch")
    controls = plan["controls"].copy()
    selected = controls[TARGET.key]["genome"]
    previous = {**selected, "vol_target_ann": source["incumbent_vol_target_ann"]}
    if (fingerprint_json(previous) != source["incumbent_genome_sha256"]
            or fingerprint_json(selected) != source["candidate_genome_sha256"]):
        raise ValueError("Frozen SOXL.L genome mismatch")
    controls[TARGET.key] = {**controls[TARGET.key], "version": 1, "genome": previous}
    # Pin the neutral values for genes introduced since the parent experiment.
    for key, entry in controls.items():
        genome = {**plan["neutral_genes"], **entry["genome"]}
        if StrategyGenome.from_dict(genome).to_dict() != genome:
            raise ValueError(f"Frozen {key} genome no longer matches the engine")
        controls[key] = {**entry, "genome": genome}
    selected = {**plan["neutral_genes"], **selected}
    dates = _live_dates(market.features[TARGET.key])
    end = pd.Timestamp(source["oos_end"])
    result = {
        "mode": "HISTORICAL_REPLAY" if replay else "FORWARD",
        "parent_id": plan["parent_id"],
        "plan_sha256": fingerprint_json(plan),
        "cutoff": source["oos_end"],
        "champion_registry_modified": False,
    }
    if replay:
        dates = dates[(dates >= pd.Timestamp(source["oos_start"])) & (dates <= end)]
        expected = source["live_bars"] - round(source["live_bars"] * source["run_config"]["split_fraction"])
        if len(dates) != expected or dates[-1] != end or dates[0] != pd.Timestamp(source["oos_start"]):
            raise ValueError("Original SOXL.L evaluation window unavailable")
    else:
        required = plan["bars"]
        dates = dates[dates > end][:required]
        result.update(required_bars=required, observed_bars=len(dates))
        if len(dates) < required:
            return {**result, "status": "WAITING"}
        if any(not dates.isin(_live_dates(market.features[a.key])).all() for a in UK_ASSETS):
            return {**result, "status": "INCOMPLETE_UK_DATA"}

    comparison = evaluate_window(market, controls, StrategyGenome.from_dict(selected), dates)
    return {**result, **comparison, "status": "EVALUATED"}
