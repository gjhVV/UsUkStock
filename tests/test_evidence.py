"""Contracts for reproducible comparison, research memory and publication."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from usuk_quant.config import DATA_DIR
from usuk_quant.data.fetcher import _save_cached_df, fetch_all_market_data
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution import continuous_researcher as research
from usuk_quant.evolution import uk_ablation
from usuk_quant.evolution.genetic_evolver import evaluate_promotion, proposed_champions
from usuk_quant.evolution.ledger import fingerprint_json, record_daily_signals
from usuk_quant.pipeline import validate_snapshot_invariants


def test_promotion_requires_actual_calmar_gain_and_complete_evidence():
    baseline = dict(cagr_pct=30, alpha_cagr_pct=10, mdd_pct=-30, sharpe=1, calmar=1)
    candidate = dict(baseline, cagr_pct=40, alpha_cagr_pct=20, bh_cagr_pct=20,
                     trade_count=6, exposure_pct=35, calmar=1.02)
    assert evaluate_promotion(baseline, candidate)[0] == "PROMOTED"
    assert evaluate_promotion(baseline, candidate, 0.021)[0] == "KEPT_CHAMPION"
    assert evaluate_promotion(baseline, candidate, portfolios=(baseline, baseline))[0] == "KEPT_CHAMPION"
    for bad in (dict(calmar=float("nan")), dict(exposure_pct=None), dict(trade_count=0), dict(alpha_cagr_pct=0)):
        assert evaluate_promotion(baseline, candidate | bad)[0] == "REJECTED_GUARDRAIL"
    del candidate["exposure_pct"]
    assert evaluate_promotion(baseline, candidate)[0] == "REJECTED_GUARDRAIL"


def test_cache_roundtrip_is_exact_and_offline(tmp_path):
    idx = pd.date_range("2026-01-01", periods=3, name="date")
    frame = pd.DataFrame({k: [1.234567891234567, 0.00000012, 100.123456789]
                          for k in ("open", "high", "low", "close", "raw_close", "volume")}, index=idx)
    _save_cached_df(tmp_path / "TEST.json", "TEST", frame)
    data = fetch_all_market_data(["TEST"], cache_dir=tmp_path, cache_only=True)
    pd.testing.assert_frame_equal(frame.assign(is_synthetic=False), data["TEST"], check_freq=False, check_exact=True)
    with pytest.raises(ValueError, match="MISSING"):
        fetch_all_market_data(["MISSING"], cache_dir=tmp_path, cache_only=True)


def test_same_date_signal_is_immutable_and_snapshot_rejects_version_drift(tmp_path):
    path = tmp_path / "ledger.jsonl"
    first = {"asset_key": "SOXL4_L", "date": "2026-12-24", "target_weight_pct": 10}
    record_daily_signals([first], path)
    assert record_daily_signals([dict(first, target_weight_pct=80)], path) == [first]
    registry = json.loads((DATA_DIR / "champions.json").read_text())
    snap = json.loads((DATA_DIR / "dashboard_snapshot.json").read_text())
    snap["assets"]["SOXL4_L"]["evolution"]["champion_version"] += 1
    with pytest.raises(ValueError, match="SOXL4_L: champion registry mismatch"):
        validate_snapshot_invariants(snap, registry)


def test_forward_window_excludes_synthetic_rows_and_freezes_first_63(monkeypatch):
    dates = pd.bdate_range("2026-12-24", periods=69)
    frame = pd.DataFrame({"is_synthetic": False}, index=dates)
    frame.iloc[1, 0] = True
    market = SimpleNamespace(features={a.key: frame.iloc[:64] for a in uk_ablation.UK_ASSETS})
    waiting = uk_ablation.fixed_comparison(market)
    assert waiting["observed_bars"] == 62 and waiting["status"] == "WAITING"
    assert "oos" not in waiting

    def check_inputs(market, controls, candidate, interval):
        assert controls["SOXL4_L"]["genome"]["vol_target_ann"] == 28
        assert candidate.vol_target_ann == 20 and controls["QQQ5_L"]["version"] == 2
        assert interval.equals(dates[2:65])
        return {"oos_bars": len(interval)}

    monkeypatch.setattr(uk_ablation, "evaluate_window", check_inputs)
    market.features = {a.key: frame for a in uk_ablation.UK_ASSETS}
    market.features["SMH3_L"] = frame.drop(dates[50])
    assert uk_ablation.fixed_comparison(market)["status"] == "INCOMPLETE_UK_DATA"
    market.features["SMH3_L"] = frame
    done = uk_ablation.fixed_comparison(market)
    assert done["oos_bars"] == 63 and done["status"] == "EVALUATED"
    assert not done["champion_registry_modified"]


def test_research_uses_matched_incumbent_and_reuses_models(tmp_path, monkeypatch):
    asset = research.TARGET_ASSETS[0]
    key = asset.key
    baseline = StrategyGenome()
    candidate = StrategyGenome(vol_target_ann=25)
    paths = {k: tmp_path / k for k in ("champions_path", "memory_path", "snapshot_path")}
    registry = {key: {"version": 1, "oos_metrics": {"calmar": 9}, "genome": baseline.to_dict()}}
    paths["champions_path"].write_text(json.dumps(registry))
    frame = pd.DataFrame({"p": [1.0, 2.0]}, index=pd.bdate_range("2026-01-01", periods=2))
    reports = {key: SimpleNamespace(strategy_probs=np.array([np.nan, 0.59]))}
    market = SimpleNamespace(features={key: frame}, primary=reports, meta=reports)
    outcome = SimpleNamespace(
        incumbent_genome=baseline, incumbent_oos_metrics={"calmar": 1.0},
        challenger_genome=candidate, challenger_oos_metrics={"calmar": 1.1, "mdd_pct": -25, "cagr_pct": 28},
        promotion_verdict="KEPT_CHAMPION", promotion_reason="CAGR", oos_split_date="2026-01-01",
    )
    monkeypatch.setattr(research, "TARGET_ASSETS", [asset])
    monkeypatch.setattr(research, "fetch_all_market_data", lambda **kwargs: {})
    monkeypatch.setattr(research, "prepare_market", lambda raw: market)
    monkeypatch.setattr(research, "evolve_asset_strategy", lambda **kwargs: outcome)
    monkeypatch.setattr(research, "select_research_arm", lambda *args: ("micro_vol_vix", (), 1.0))
    calls = []
    monkeypatch.setattr(research, "run_full_pipeline", lambda **kwargs: calls.append(kwargs))
    summary = research.run_offhours_research_session(rounds=2, force_research=True, **paths)
    assert summary["experiments_logged"] == 1
    assert len(calls) == 1 and calls[0]["market"] is market
    row = json.loads(paths["memory_path"].read_text())
    assert row["oos_calmar_delta"] == 0.1 and row["reason"] == "CAGR"
    assert fingerprint_json(row["incumbent_genome"] | row["changed_genes"]) == row["challenger_sha256"]
    assert proposed_champions(registry, {key: outcome}) == registry
    assert json.loads(paths["champions_path"].read_text()) == registry


def test_snapshot_contract_links_strategy_history_and_replay():
    registry = json.loads((DATA_DIR / "champions.json").read_text())
    snapshot = json.loads((DATA_DIR / "dashboard_snapshot.json").read_text())
    history = json.loads((DATA_DIR / "evolution_history.jsonl").read_text().splitlines()[-1])
    assert snapshot["evolution_history"][0]["experiment_fingerprint"] == history["experiment_fingerprint"]
    for key, record in registry.items():
        comparison = history["assets"][key]["oos"]
        genome_id = fingerprint_json(record["genome"])
        assert comparison["champion_genome_sha256"] == genome_id
        assert comparison["champion_version"] == record["version"]
        assert comparison["champion_metrics"] == snapshot["assets"][key]["evolution"]["champion_oos_metrics"]
        source = record.get("oos_metrics_source")
        if source:
            report = json.loads((DATA_DIR.parent / source["report"]).read_text())
            assert report.pop("experiment_fingerprint") == source["experiment_fingerprint"]
            report.pop("source_revision")
            assert fingerprint_json(report) == source["experiment_fingerprint"]
            assert report["candidate_genome_sha256"] == genome_id
            assert report["oos"]["asset"]["candidate"] == record["oos_metrics"]
            assert report["gate_verdict"] == "PASS"
