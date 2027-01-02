"""Regression tests for the immutable T+1 audit trail."""

import json

import pandas as pd
import pytest

from usuk_quant.evolution.ledger import record_daily_signals
from usuk_quant.evolution.live_tracker import evaluate_forward_live_track_record


def _signal(day, weight=50.0):
    return {"date": day, "asset_key": "TQQQ", "target_weight_pct": weight}


def test_first_declaration_survives_reruns_and_preexisting_duplicates(tmp_path):
    ledger = tmp_path / "signal_ledger.jsonl"
    first = _signal("2026-01-05")
    revised = _signal("2026-01-05", 100)
    assert record_daily_signals([first, revised], ledger) == [first]
    ledger.write_text(json.dumps(first) + "\n" + json.dumps(revised) + "\n")
    assert record_daily_signals([revised], ledger) == [first]
    assert json.loads(ledger.read_text()) == first


def test_damaged_ledger_cannot_be_silently_rewritten(tmp_path):
    ledger = tmp_path / "signal_ledger.jsonl"
    original = json.dumps(_signal("2026-01-05")) + '\n{"date":'
    ledger.write_text(original)
    with pytest.raises(ValueError):
        record_daily_signals([_signal("2026-01-06")], ledger)
    assert ledger.read_text() == original


def test_forward_milestone_waits_for_63_graded_sessions(tmp_path):
    days = pd.bdate_range("2026-01-05", periods=64)
    ledger = tmp_path / "signal_ledger.jsonl"
    record_daily_signals([_signal(day) for day in days[:-1].strftime("%Y-%m-%d")], ledger)
    prices = pd.DataFrame({"open": 100.0, "close": 100.0}, index=days)

    def grade(frame):
        return evaluate_forward_live_track_record({"TQQQ": frame}, ledger, tmp_path / "stance.json")

    pending = grade(prices.iloc[:-1])
    assert pending["recorded_days"] == 63 and pending["graded_forward_days"] == 62
    assert pending["stage"] == "ACCUMULATING"
    assert pending["milestone_progress_pct"] == 98.4
    complete = grade(prices)
    assert complete["graded_forward_days"] == 63
    assert complete["stage"] == "OFFICIAL_VERIFIED"
    assert complete["milestone_progress_pct"] == 100.0


@pytest.mark.parametrize("field,position,bad", [("open", 1, float("nan")), ("close", 1, float("inf")), ("close", 0, 0)])
def test_missing_or_invalid_t_plus_one_prices_cannot_earn_credit(tmp_path, field, position, bad):
    days = pd.bdate_range("2026-01-05", periods=2)
    ledger = tmp_path / "signal_ledger.jsonl"
    record_daily_signals([_signal("2026-01-05")], ledger)
    prices = pd.DataFrame({"open": 100.0, "close": 100.0}, index=days)
    prices.loc[days[position], field] = bad
    result = evaluate_forward_live_track_record({"TQQQ": prices}, ledger, tmp_path / "stance.json")
    assert result["graded_forward_days"] == 0
    assert result["milestone_progress_pct"] == 0.0
    assert result["curve"]["dates"] == []


def test_tqqq_benchmark_never_compares_different_sessions(tmp_path):
    dates = pd.bdate_range("2026-01-05", periods=3)
    ledger = tmp_path / "signal_ledger.jsonl"
    record_daily_signals([_signal("2026-01-05"), _signal("2026-01-06")], ledger)
    prices = pd.DataFrame({"open": 100.0, "close": 100.0}, index=dates)
    raw = {"TQQQ": prices.copy(), "QQQ": prices.copy()}
    raw["TQQQ"].loc[dates[1], "open"] = float("nan")
    raw["QQQ"].loc[dates[2], "open"] = float("nan")
    result = evaluate_forward_live_track_record(raw, ledger, tmp_path / "stance.json")
    assert result["per_asset"]["TQQQ"]["graded_days"] == 1
    assert result["tqqq_benchmarks"] is None
