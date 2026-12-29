"""승격 심사: OOS에서 200일선을 이기고, 학습 구간 탐색의 과최적화 확률(PBO)이 한도 이하여야 한다."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_zero_leakage_and_quant import _make_mock_universe
from usuk_quant.config import ASSET_BY_KEY, EVOLUTION_POLICY
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution import genetic_evolver as ge
from usuk_quant.indicators.quant_signals import build_asset_feature_frame

TQQQ = ASSET_BY_KEY["TQQQ"]


@pytest.fixture(scope="module")
def feat():
    raw = _make_mock_universe(periods=700)
    return build_asset_feature_frame(TQQQ, raw["TQQQ"], raw)


def _metrics(cagr, calmar, sharpe):
    return {
        "total_return_pct": cagr, "cagr_pct": cagr, "mdd_pct": -30.0, "calmar": calmar, "sharpe": sharpe,
        "alpha_cagr_pct": cagr - 5.0, "trade_count": 50, "exposure_pct": 60.0,
        "bh_total_return_pct": 5.0, "bh_cagr_pct": 5.0, "bh_mdd_pct": -60.0, "bh_sharpe": 0.3, "bh_calmar": 0.1,
    }


def _verdict(monkeypatch, feat, *, pbo, sma_sharpe=0.5, sma_calmar=0.5):
    """기존 챔피언과 단순 보유를 크게 이긴 도전자를 두 관문에 통과시켜 본다."""
    incumbent = StrategyGenome()
    monkeypatch.setattr(ge, "run_backtest", lambda f, a, g, **k: SimpleNamespace(
        metrics=_metrics(10.0, 0.3, 0.4) if g == incumbent.clipped() else _metrics(60.0, 2.0, 1.5)))
    monkeypatch.setattr(ge, "run_tqqq_benchmarks", lambda *a: {"sma200": {"cagr_pct": 20.0, "sharpe": sma_sharpe, "calmar": sma_calmar}})
    challenger = StrategyGenome(sma_anchor=150)
    monkeypatch.setattr(ge, "_search_in_sample", lambda *a: (challenger, pbo))
    return ge.evolve_asset_strategy(feat, TQQQ, None, incumbent=incumbent)


def test_robust_challenger_is_promoted(monkeypatch, feat):
    assert _verdict(monkeypatch, feat, pbo=0.05).promotion_verdict == "PROMOTED"


def test_overfit_search_is_not_promoted(monkeypatch, feat):
    out = _verdict(monkeypatch, feat, pbo=EVOLUTION_POLICY["promotion_max_pbo"] + 0.01)
    assert out.promotion_verdict == "REJECTED_GUARDRAIL"
    assert "과최적화 확률" in out.promotion_reason
    assert out.champion_genome == StrategyGenome().clipped()


@pytest.mark.parametrize("sma", ({"sma_sharpe": 1.6}, {"sma_calmar": 2.1}))
def test_challenger_must_beat_sma200_on_both_sharpe_and_calmar(monkeypatch, feat, sma):
    out = _verdict(monkeypatch, feat, pbo=0.05, **sma)
    assert out.promotion_verdict == "REJECTED_GUARDRAIL"
    assert "200일선" in out.promotion_reason


def test_grid_is_27_distinct_strategies_and_18_where_the_dip_cap_binds():
    # 급락 매수 50%와 100%는 상한 30%에서 같은 전략이므로 한 번만 센다 (중복은 PBO 순위를 왜곡)
    for key, size in (("TQQQ", 27), ("QQQ5_L", 27), ("SOXL", 18), ("SOXL4_L", 18), ("SMH3_L", 18)):
        grid = ge._candidate_grid(ASSET_BY_KEY[key])
        assert len(grid) == size
        assert len({str(g) for g in grid}) == size
        assert all(g == g.clipped() for g in grid)


def test_search_picks_the_best_in_sample_sharpe_deterministically(feat):
    grid = ge._candidate_grid(TQQQ)
    best, pbo = ge._search_in_sample(feat.iloc[:480], TQQQ, grid, None, None, 210)
    assert best in grid and 0.0 <= pbo <= 1.0
    assert ge._search_in_sample(feat.iloc[:480], TQQQ, grid, None, None, 210) == (best, pbo)
    excess = ge._in_sample_excess_returns(feat.iloc[:480], TQQQ, grid, None, None, 210)
    sharpe = [r.mean() / r.std(ddof=1) for r in excess]
    assert best == grid[int(np.argmax(sharpe))]


def test_search_never_sees_oos_rows(monkeypatch, feat):
    seen = {}

    def spy(window, asset, genomes, ml, meta, warmup):
        seen.update(last=window.index[-1], tried=len(genomes))
        return genomes[0], 0.0

    monkeypatch.setattr(ge, "_search_in_sample", spy)
    out = ge.evolve_asset_strategy(feat, TQQQ, None, incumbent=StrategyGenome())
    assert seen["last"].strftime("%Y-%m-%d") < out.oos_split_date
    assert seen["tried"] == 27


def test_outcome_and_registry_carry_the_gate_results(monkeypatch, feat, tmp_path):
    path = tmp_path / "champions.json"
    promoted = _verdict(monkeypatch, feat, pbo=0.05)
    gate = {k: promoted.to_dict()[k] for k in ("search_pbo", "max_pbo", "beats_sma200")}
    assert gate == {"search_pbo": 0.05, "max_pbo": EVOLUTION_POLICY["promotion_max_pbo"], "beats_sma200": True}
    entry = ge.update_champion_registry({"TQQQ": promoted}, path)["TQQQ"]
    assert (entry["search_pbo"], entry["beats_sma200"]) == (0.05, True)

    # 탈락한 도전자의 수치가 자리를 지킨 챔피언의 것으로 남으면 안 된다
    rejected = _verdict(monkeypatch, feat, pbo=0.9)
    assert rejected.to_dict()["search_pbo"] == 0.9
    entry = ge.update_champion_registry({"TQQQ": rejected}, path)["TQQQ"]
    assert (entry["search_pbo"], entry["beats_sma200"]) == (0.05, True)


def test_pbo_is_reported_even_when_another_gate_rejects(monkeypatch, feat):
    out = _verdict(monkeypatch, feat, pbo=0.05, sma_sharpe=1.6).to_dict()
    assert out["search_pbo"] == 0.05 and out["beats_sma200"] is False
