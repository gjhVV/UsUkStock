"""승격 심사: OOS에서 200일선을 이기고, 학습 구간 탐색의 과최적화 확률(PBO)이 한도 이하여야 한다."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
    monkeypatch.setattr(ge, "_search_pbo", lambda *a, **k: pbo)
    monkeypatch.setattr(ge, "_multi_fold_is_fitness", lambda *a: (0.0 if a[5] == incumbent.clipped() else 1.0, 0.0, 0.0))
    return ge.evolve_asset_strategy(feat, TQQQ, None, incumbent=incumbent, population_size=12, generations=1)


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


def test_pbo_uses_only_the_window_it_is_given(feat):
    genomes = ge._archetype_seeds(3.0)
    pbo = ge._search_pbo(feat.iloc[:480], TQQQ, genomes, None, None, 210)
    assert 0.0 <= pbo <= 1.0
    # 같은 전략이 반복돼도(엘리트 보존) 결과가 달라지지 않는다
    assert ge._search_pbo(feat.iloc[:480], TQQQ, genomes + genomes[:2], None, None, 210) == pbo


def test_evolution_never_passes_oos_rows_to_the_pbo_check(monkeypatch, feat):
    seen = {}

    def spy(window, asset, genomes, ml, meta, warmup):
        seen.update(last=window.index[-1], tried=len(genomes))
        return 0.0

    with monkeypatch.context() as m:
        _verdict(m, feat, pbo=0.0)
        m.setattr(ge, "_search_pbo", spy)
        out = ge.evolve_asset_strategy(feat, TQQQ, None, incumbent=StrategyGenome(), population_size=12, generations=2)
    assert seen["last"].strftime("%Y-%m-%d") < out.oos_split_date
    assert seen["tried"] == 24  # 두 세대에서 시도한 전략 전부


def test_search_with_a_single_distinct_strategy_fails_closed(feat):
    g = ge._archetype_seeds(3.0)[0]
    assert ge._search_pbo(feat.iloc[:480], TQQQ, [g, g], None, None, 210) == 1.0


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


def test_pbo_is_null_when_an_earlier_gate_already_rejected(monkeypatch, feat):
    out = _verdict(monkeypatch, feat, pbo=0.05, sma_sharpe=1.6).to_dict()
    assert out["search_pbo"] is None and out["beats_sma200"] is False


def test_same_seed_gives_the_same_search_in_every_process():
    code = (
        "import sys; sys.path[:0] = ['src', 'tests']\n"
        "from test_zero_leakage_and_quant import _make_mock_universe\n"
        "from usuk_quant.config import ASSET_BY_KEY\n"
        "from usuk_quant.evolution.genetic_evolver import evolve_asset_strategy\n"
        "from usuk_quant.indicators.quant_signals import build_asset_feature_frame\n"
        "a = ASSET_BY_KEY['TQQQ']; raw = _make_mock_universe(periods=500)\n"
        "f = build_asset_feature_frame(a, raw['TQQQ'], raw)\n"
        "print(evolve_asset_strategy(f, a, None, population_size=16, generations=2).challenger_genome)\n"
    )
    root = Path(__file__).resolve().parents[1]
    runs = [
        subprocess.run([sys.executable, "-c", code], cwd=root, env={**os.environ, "PYTHONHASHSEED": s},
                       capture_output=True, text=True, check=True).stdout
        for s in ("1", "2")
    ]
    assert runs[0] == runs[1]
