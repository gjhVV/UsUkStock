"""체결 계약: close[t]에서 결정한 비중은 open[t+1]에 체결된다 (같은 종가 체결 금지)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from usuk_quant.config import ASSET_BY_KEY, DATA_DIR
from usuk_quant.engine import backtester, inverse_lane
from usuk_quant.engine.backtester import run_backtest
from usuk_quant.engine.portfolio import build_multi_asset_portfolio
from usuk_quant.evolution import genetic_evolver
from usuk_quant.evolution.live_tracker import evaluate_forward_live_track_record
from usuk_quant.indicators.market_pulse import PULSE_CORRECTION

TQQQ = ASSET_BY_KEY["TQQQ"]
COST = 0.001


def _backtest(monkeypatch, opens, closes, weights):
    n = len(closes)
    idx = pd.bdate_range("2026-01-05", periods=n)
    feat = pd.DataFrame(
        {
            "a_open": opens,
            "a_close": closes,
            "a_ret1": pd.Series(closes).pct_change().fillna(0.0).to_numpy(),
            "cash_ret1": 0.0,
            "u_close": closes,
        },
        index=idx,
    )
    monkeypatch.setattr(
        backtester,
        "generate_artistic_weights",
        lambda *a, **k: (np.array(weights, dtype=float), ["X"] * n, [""] * n, np.full(n, np.nan)),
    )
    return run_backtest(feat, TQQQ, genome=None)


def test_backtest_entry_misses_overnight_gap_and_exit_takes_it(monkeypatch):
    # 매수 신호(0일) 뒤 +10% 갭은 못 먹고, 청산 신호(1일) 뒤 -20% 갭은 그대로 맞는다.
    res = _backtest(
        monkeypatch,
        opens=[100.0, 110.0, 96.8, 50.0, 50.0, 50.0],
        closes=[100.0, 121.0, 90.0, 50.0, 50.0, 50.0],
        weights=[1, 0, 0, 0, 0, 0],
    )
    eq = res.equity_curve.to_numpy()
    assert eq[1] == pytest.approx(121 / 110 - COST)
    assert eq[2] / eq[1] == pytest.approx(96.8 / 121 - COST)
    assert eq[-1] == pytest.approx(eq[2])


def test_trade_ledger_records_next_open_fill_prices(monkeypatch):
    res = _backtest(
        monkeypatch,
        opens=[100.0, 110.0, 96.8, 50.0, 50.0, 50.0],
        closes=[100.0, 121.0, 90.0, 50.0, 50.0, 50.0],
        weights=[1, 0, 0, 0, 0, 0],
    )
    buy, sell = res.trades
    assert (buy["price"], sell["price"]) == (110.0, 96.8)
    assert sell["pnl_pct"] == pytest.approx((96.8 / 110 - 1 - 2 * COST) * 100, abs=0.01)


def test_strategy_search_does_not_reward_unreachable_overnight_gaps(monkeypatch):
    # 이틀마다 진입, 진입 직후 밤에만 오르고 장중에는 제자리 → 시가 체결로는 수익이 없어야 한다.
    n = 60
    w = np.tile([1.0, 0.0], n // 2)
    gaps = np.concatenate(([0.0], np.where(w[:-1] > 0, 0.02, 0.0)))
    price = 100.0 * np.cumprod(1.0 + gaps)
    feat = pd.DataFrame({"a_open": price, "a_close": price, "cash_ret1": 0.0})
    monkeypatch.setattr(genetic_evolver, "generate_artistic_weights", lambda *a, **k: (w, [], [], None))
    returns = genetic_evolver._in_sample_excess_returns(feat, TQQQ, [None], None, None, 0)
    assert returns.sum() <= 0.0


def _portfolio(asset_df, weights, calendar_df, cash):
    ones = pd.Series(1.0, index=asset_df.index)

    class Res:
        equity_curve = ones

    Res.weights = weights
    feat = asset_df.assign(u_roc20_pct=0.0)
    specs, results, feats = [TQQQ], {"TQQQ": Res}, {"TQQQ": feat}
    if calendar_df is not None:
        class Flat:
            equity_curve = pd.Series(1.0, index=calendar_df.index)
            weights = np.zeros(len(calendar_df))

        specs.append(ASSET_BY_KEY["QQQ5_L"])
        results["QQQ5_L"] = Flat
        feats["QQQ5_L"] = calendar_df.assign(u_roc20_pct=0.0)
    return build_multi_asset_portfolio("p", "p", specs, results, feats, cash)


def _flat_frame(idx):
    return pd.DataFrame({"a_open": 100.0, "a_close": 100.0}, index=idx)


def test_portfolio_entry_misses_overnight_gap():
    idx = pd.bdate_range("2026-01-05", periods=30)
    df = _flat_frame(idx)
    df.loc[idx[11]:, :] = 150.0  # 10일 종가 신호 → 11일 시가에 +50% 갭
    w = np.where(np.arange(30) >= 10, 1.0, 0.0)
    cash = pd.DataFrame({"close": 100.0}, index=idx)
    port = _portfolio(df, w, None, cash)
    assert port["metrics"]["total_return_pct"] == pytest.approx(-COST * 100, abs=0.01)


def test_portfolio_waits_for_asset_own_market_to_open():
    # 11일은 TQQQ만 휴장. 주문은 12일 시가(+50% 갭)에 체결되므로 갭 수익이 없어야 한다.
    full = pd.bdate_range("2026-01-05", periods=30)
    idx = full.delete(11)
    df = _flat_frame(idx)
    df.loc[full[12]:, :] = 150.0
    w = np.where(idx >= full[10], 1.0, 0.0)
    cash = pd.DataFrame({"close": 100.0}, index=full)
    port = _portfolio(df, w, _flat_frame(full), cash)
    assert port["metrics"]["total_return_pct"] == pytest.approx(-COST * 100, abs=0.01)


def test_live_tracker_grades_from_next_open(tmp_path):
    idx = pd.bdate_range("2026-01-05", periods=2)
    raw = {
        "TQQQ": pd.DataFrame({"open": [100.0, 110.0], "close": [100.0, 121.0]}, index=idx),
        "BIL": pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx),
    }
    ledger = tmp_path / "l.jsonl"
    ledger.write_text(json.dumps({"date": "2026-01-05", "asset_key": "TQQQ", "target_weight_pct": 100.0}))
    res = evaluate_forward_live_track_record(raw, ledger, tmp_path / "none.json")
    assert res["per_asset"]["TQQQ"]["cum_return_pct"] == pytest.approx(9.9, abs=0.01)


def test_inverse_lane_fills_at_next_open():
    n = 320
    idx = pd.bdate_range("2022-01-03", periods=n)
    q = np.full(n, 100.0)
    q[250:] = 80.0
    # 250일 급락 = 10일선 이탈 = 진입 신호
    sq_c = np.full(n, 50.0)
    sq_o = sq_c.copy()
    sq_o[251:] = sq_c[251:] = 60.0  # 신호 다음 날 시가에 +20% 갭
    px = lambda o, c: pd.DataFrame({"open": o, "close": c}, index=idx)
    raw = {"QQQ": px(q, q), "SQQQ": px(sq_o, sq_c), "BIL": px(100.0, 100.0)}
    macro = pd.DataFrame({"vix_level": 30.0, "pulse_dual_state": float(PULSE_CORRECTION)}, index=idx)
    trade = inverse_lane.run_separate_inverse_lane(raw, macro)["recent_trades"][-1]
    assert trade["entry_date"] == idx[250].strftime("%Y-%m-%d")
    assert trade["entry_price"] == 60.0
    assert trade["pnl_pct"] == pytest.approx(-0.2)


def test_snapshot_publishes_even_when_strategy_trails_buy_and_hold():
    from usuk_quant.pipeline import validate_snapshot_invariants

    snap = json.loads((DATA_DIR / "dashboard_snapshot.json").read_text(encoding="utf-8"))
    metrics = snap["assets"]["SMH3_L"]["extended_backtest"]["metrics"]
    metrics["alpha_cagr_pct"] = -5.0
    validate_snapshot_invariants(snap)
    metrics["alpha_cagr_pct"] = float("nan")
    with pytest.raises(ValueError, match="alpha_cagr_pct"):
        validate_snapshot_invariants(snap)
