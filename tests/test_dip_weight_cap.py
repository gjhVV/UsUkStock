"""반도체 3종목의 하락 추세 급락 매수 비중은 30%를 넘지 않는다 (DECISIONS 10번)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usuk_quant.config import ASSET_BY_KEY
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.genome import StrategyGenome
from usuk_quant.evolution import genetic_evolver

SEMIS = ("SOXL", "SOXL4_L", "SMH3_L")
BIG_DIP = StrategyGenome(dip_alloc=0.80, vol_target_ann=20.0, vol_scale_power=1.0, min_rebalance_delta=0.20)


def _feat(**overrides) -> pd.DataFrame:
    """평온한 하락 추세(현금) 6일. 넘겨준 열만 바꿔 신호를 만든다."""
    cols = {
        "a_open": 100.0, "a_close": 100.0, "a_ret1": 0.0, "a_atr20_pct": 3.0, "cash_ret1": 0.0,
        "u_close": 100.0, "u_dist_sma200_pct": -20.0, "u_dist_sma50_pct": -10.0, "u_vol20_ann": 40.0,
        "u_wavelet_ratio": 1.0, "u_kalman_slope5_pct": 0.0, "u_sqz_mom_pct": 0.0,
        "u_rsi2": 50.0, "u_rsi14": 40.0, "u_price_z20": -1.0,
        "vix_level": 25.0, "vix_term_ratio": 0.95, "vix_off_peak_pct": -5.0, "fear_greed_score": 50.0,
        **overrides,
    }
    return pd.DataFrame(cols, index=pd.bdate_range("2026-01-05", periods=6))


DIP = {"u_rsi2": [50.0, 50.0, 3.0, 10.0, 10.0, 10.0], "u_price_z20": [-1.0, -1.0, -2.6, -2.0, -2.0, -2.0]}


def _weights(key: str, feat: pd.DataFrame, genome: StrategyGenome) -> np.ndarray:
    return run_backtest(feat, ASSET_BY_KEY[key], genome).weights


@pytest.mark.parametrize("key", SEMIS)
def test_semis_dip_buy_is_capped_at_30pct(key):
    np.testing.assert_allclose(_weights(key, _feat(**DIP), BIG_DIP)[2:], 0.30)


@pytest.mark.parametrize("key", ("TQQQ", "QQQ5_L"))
def test_nasdaq_dip_buy_is_not_capped(key):
    np.testing.assert_allclose(_weights(key, _feat(**DIP), BIG_DIP)[2:], 0.80)


def test_cap_overrides_rebalance_band_when_trend_position_turns_into_dip():
    # 추세 비중 40% 보유 중 추세 이탈 + 급락: 차이(10%p)가 재조정 밴드(20%p)보다 작아도 30%로 줄인다.
    feat = _feat(**DIP, u_dist_sma200_pct=[5.0, 5.0, -20.0, -20.0, -20.0, -20.0], u_vol20_ann=50.0)
    w = _weights("SOXL", feat, BIG_DIP)
    assert w[1] == pytest.approx(0.40)
    np.testing.assert_allclose(w[2:], 0.30)


def test_bear_fear_buy_is_capped_but_bull_fear_floor_is_not():
    fear = {"fear_greed_score": 5.0, "u_rsi2": 12.0}
    g = StrategyGenome(dip_alloc=0.0, fg_fear_th=15.0, fg_fear_floor=0.50, vol_target_ann=16.0, vol_scale_power=1.0)
    assert _weights("SOXL", _feat(**fear), g)[-1] == pytest.approx(0.30)
    assert _weights("SOXL", _feat(**fear, u_dist_sma200_pct=5.0), g)[-1] == pytest.approx(0.50)


def test_evolution_scores_the_capped_weights(monkeypatch):
    seen = []
    monkeypatch.setattr(
        genetic_evolver, "next_open_returns", lambda w, *a: seen.append(w.max()) or (np.zeros(len(w)), w)
    )
    feat = _feat(**DIP).assign(a_open=100.0, cash_ret1=0.0)
    genetic_evolver._in_sample_excess_returns(feat, ASSET_BY_KEY["SOXL"], [BIG_DIP], None, None, 0)
    assert seen[0] == pytest.approx(0.30)
