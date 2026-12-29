"""TQQQ 챔피언의 비교 기준(TQQQ 200일선, QQQ 보유)은 챔피언과 같은 날짜·시가 체결·비용으로 채점한다."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from usuk_quant.engine.benchmarks import run_tqqq_benchmarks
from usuk_quant.evolution.live_tracker import evaluate_forward_live_track_record

COST = 0.001


def _px(opens, closes, idx):
    return pd.DataFrame({"open": opens, "close": closes}, index=idx, dtype=float)


def test_sma200_benchmark_fills_at_next_open_and_qqq_is_held():
    n = 30
    idx = pd.bdate_range("2026-01-05", periods=n)
    # 10일 종가에 200일선 회복 → 11일 시가(+50% 갭)에 매수 → 11일 장중 +10%, 이후 보합
    opens = np.r_[np.full(11, 100.0), 150.0, np.full(n - 12, 165.0)]
    closes = np.r_[np.full(11, 100.0), np.full(n - 11, 165.0)]
    feat = pd.DataFrame(
        {
            "a_open": opens, "a_close": closes, "cash_ret1": 0.0,
            "u_close": np.r_[np.full(15, 100.0), np.full(n - 15, 120.0)],
            "u_dist_sma200_pct": np.where(np.arange(n) >= 10, 1.0, -1.0),
        },
        index=idx,
    )
    b = run_tqqq_benchmarks(feat, idx[0], COST)
    assert b["sma200"]["total_return_pct"] == pytest.approx((1.10 - COST - 1) * 100, abs=0.01)
    assert b["qqq"]["total_return_pct"] == pytest.approx(20.0)
    # 구간을 늦게 시작하면 그 전 수익은 빠진다
    late = run_tqqq_benchmarks(feat, idx[20], COST)
    assert late["qqq"]["total_return_pct"] == pytest.approx(0.0)


def _live(tmp_path, qqq_last, ledger_days):
    n = 260
    idx = pd.bdate_range("2025-01-06", periods=n)
    flat = np.full(n, 100.0)
    q_c, q_o, t_c, t_o = flat.copy(), flat.copy(), flat.copy(), flat.copy()
    q_c[-4:-1] = qqq_last  # 마지막 4일 중 앞 3일의 종가가 200일선 위/아래를 정한다
    q_o[-1], q_c[-1] = 100.0, 102.0
    t_o[-1], t_c[-1] = 110.0, 121.0
    raw = {"TQQQ": _px(t_o, t_c, idx), "QQQ": _px(q_o, q_c, idx), "BIL": _px(flat, flat, idx)}
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("\n".join(
        json.dumps({"date": idx[i].strftime("%Y-%m-%d"), "asset_key": "TQQQ", "target_weight_pct": 50.0})
        for i in ledger_days
    ))
    return evaluate_forward_live_track_record(raw, ledger, tmp_path / "none.json")


def test_live_benchmarks_share_the_champions_graded_days(tmp_path):
    res = _live(tmp_path, 101.0, [-2])
    b = res["tqqq_benchmarks"]
    assert b["graded_days"] == res["per_asset"]["TQQQ"]["graded_days"] == 1
    assert b["champion_pct"] == res["per_asset"]["TQQQ"]["cum_return_pct"] == pytest.approx(4.95, abs=0.01)
    assert b["sma200_pct"] == pytest.approx(9.9, abs=0.01)   # 시가 110 → 종가 121, 비용 10bp
    assert b["qqq_pct"] == pytest.approx(1.9, abs=0.01)      # 시가 100 → 종가 102, 비용 10bp


def test_live_sma200_benchmark_stays_in_cash_below_the_average(tmp_path):
    assert _live(tmp_path, 99.0, [-2])["tqqq_benchmarks"]["sma200_pct"] == 0.0


def test_live_benchmarks_are_absent_until_a_day_is_graded(tmp_path):
    assert _live(tmp_path, 101.0, [-1])["tqqq_benchmarks"] is None
