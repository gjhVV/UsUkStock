"""야후가 최근 거래일 종가를 비워 보내도 하루 지난 신호를 발행하지 않는다."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from usuk_quant import pipeline
from usuk_quant.config import TARGET_ASSETS
from usuk_quant.data.fetcher import parse_yahoo_chart_payload

DAY = 86400
T0 = int(pd.Timestamp("2026-12-24 14:30", tz="UTC").timestamp())


def _payload(closes, price_time, price=54.01):
    n = len(closes)
    quote = {"open": [53.0] * n, "high": [55.0] * n, "low": [52.0] * n, "close": closes, "volume": [1000] * n}
    return {"chart": {"result": [{
        "meta": {"regularMarketPrice": price, "regularMarketTime": price_time},
        "timestamp": [T0 + i * DAY for i in range(n)],
        "indicators": {"quote": [quote], "adjclose": [{"adjclose": closes}]},
    }]}}


def test_blank_latest_close_uses_same_day_regular_market_price():
    df = parse_yahoo_chart_payload(_payload([54.49, None], T0 + DAY + 6 * 3600))
    assert df.index[-1] == pd.Timestamp("2026-12-25")
    assert df["close"].iloc[-1] == pytest.approx(54.01)
    assert df["open"].iloc[-1] == pytest.approx(53.0)


def test_blank_latest_close_is_dropped_when_price_is_from_another_day():
    df = parse_yahoo_chart_payload(_payload([54.49, None], T0 + 6 * 3600))
    assert list(df.index) == [pd.Timestamp("2026-12-24")]


def test_blank_older_close_is_not_filled():
    df = parse_yahoo_chart_payload(_payload([54.49, None, 54.2], T0 + DAY + 6 * 3600))
    assert list(df.index) == [pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-26")]


def _run(monkeypatch, tmp_path, last_days):
    """직전 발행일이 모두 12-28인 상태에서 새로 받은 자산별 마지막 거래일로 파이프라인을 돌린다."""
    out = tmp_path / "snap.json"
    out.write_text(json.dumps({"assets": {a.key: {"live_signal": {"date": "2026-12-28"}} for a in TARGET_ASSETS}}))
    raw = {
        a.ticker: pd.DataFrame({"close": [1.0]}, index=[pd.Timestamp(last_days.get(a.key, "2026-12-28"))])
        for a in TARGET_ASSETS
    }
    monkeypatch.setattr(pipeline, "fetch_all_market_data", lambda **k: raw)

    def past_guard(*a, **k):
        raise InterruptedError("guard passed")

    monkeypatch.setattr(pipeline, "build_all_extended_datasets", past_guard)
    pipeline.run_full_pipeline(evolve=False, output_path=out, champions_path=tmp_path / "c.json")


def test_pipeline_refuses_to_publish_data_older_than_the_live_snapshot(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="TQQQ.*2026-12-24.*2026-12-28"):
        _run(monkeypatch, tmp_path, {"TQQQ": "2026-12-24", "QQQ5_L": "2026-12-29"})


def test_pipeline_accepts_same_day_reruns_and_newer_data(monkeypatch, tmp_path):
    with pytest.raises(InterruptedError):
        _run(monkeypatch, tmp_path, {"TQQQ": "2026-12-29"})
