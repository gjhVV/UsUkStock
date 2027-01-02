"""The simulated IBKR ledger may only record fills for exchanges that are actually open."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from usuk_quant.data.fetcher import parse_session_open
from usuk_quant.execution.ibkr_broker import execute_ibkr_paper_session

_SPEC = importlib.util.spec_from_file_location(
    "run_ibkr_paper", Path(__file__).resolve().parents[1] / "scripts" / "run_ibkr_paper.py"
)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


@pytest.mark.parametrize(
    "requested, now, expected",
    [
        ("AUTO", (2026, 12, 26, 6, 28), None),    # 토요일: 실제로 체결이 잘못 기록됐던 시각
        ("AUTO", (2027, 1, 1, 10, 0), None),      # 양 시장 휴장일
        ("ALL", (2027, 1, 1, 10, 0), None),       # 수동 실행도 폐장 중에는 체결 없음
        ("AUTO", (2026, 12, 31, 7, 50), None),    # 개장 10분 전 (시계의 여유 시간은 체결 시간이 아님)
        ("AUTO", (2026, 12, 31, 8, 15), "UK"),
        ("AUTO", (2026, 12, 31, 16, 0), "US"),    # LSE 12:30 UTC 조기 마감
        ("UK", (2026, 12, 31, 16, 0), None),
        ("ALL", (2026, 12, 31, 16, 0), "US"),
        ("AUTO", (2026, 12, 30, 15, 0), "ALL"),   # 겹침 구간
        ("US", (2026, 12, 30, 15, 0), "US"),
    ],
)
def test_only_open_markets_are_traded(requested, now, expected):
    assert runner.tradable_market(requested, datetime(*now, tzinfo=timezone.utc)) == expected


def test_closed_markets_leave_the_ledger_alone(monkeypatch):
    monkeypatch.setattr(runner, "tradable_market", lambda requested, now: None)
    monkeypatch.setattr(runner, "execute_ibkr_paper_session", lambda **kw: pytest.fail("폐장 중 체결 시도"))
    monkeypatch.setattr("sys.argv", ["run_ibkr_paper.py", "--market", "AUTO"])
    assert runner.main() == 0


def _payload(rows):
    ts = [int(datetime(2026, 12, d, 8, 0, tzinfo=timezone.utc).timestamp()) for d, *_ in rows]
    quote = {"open": [r[1] for r in rows], "close": [r[2] for r in rows], "volume": [r[3] for r in rows]}
    return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [quote]}}]}}


@pytest.mark.parametrize(
    "last_bar, expected",
    [
        ((31, 1.15, None, 5000), 1.15),   # 장중: 종가가 비어 있어도 시가는 확정
        ((31, None, 1.17, 5000), None),   # 시가가 없으면 현재가로 대신하지 않음
        ((31, 1.176, 1.176, 0), None),    # 거래 없음: 야후가 전일 가격을 채워 둔 값
        ((30, 1.223, 1.176, 5000), None),  # 아직 당일 봉이 없음
    ],
)
def test_session_open_is_todays_traded_open_or_nothing(last_bar, expected):
    payload = _payload([(29, 1.245, 1.23, 3000), last_bar])
    assert parse_session_open(payload, "2026-12-31") == expected


def _run(tmp_path, opens, alloc, holdings=None, cash=100_000.0, session_date="2026-12-31"):
    snap = {
        "meta": {"market_date": "2026-12-30"},
        "portfolios": {"master_us_uk": {"latest_allocation_pct": alloc}},
        "assets": {"TQQQ": {"live_signal": {"close": 50.0}}, "QQQ5_L": {"live_signal": {"close": 2.0}}},
    }
    snap_path, ledger_path = tmp_path / "snap.json", tmp_path / "ledger.json"
    snap_path.write_text(json.dumps(snap), encoding="utf-8")
    if not ledger_path.exists():
        ledger_path.write_text(json.dumps({"cash_usd": cash, "holdings": holdings or {}, "history": []}), encoding="utf-8")
    execute_ibkr_paper_session(snap_path, opens, session_date, ledger_path=ledger_path, dry_run=True)
    return json.loads(ledger_path.read_text(encoding="utf-8"))


def test_sell_fills_at_the_next_open_and_keeps_the_gap_out_of_slippage(tmp_path):
    ledger = _run(tmp_path, {"QQQ5_L": 1.8}, {"QQQ5_L": 0.0}, holdings={"QQQ5_L": 1000}, cash=0.0)
    fill = ledger["history"][0]
    assert fill["fill_price"] == pytest.approx(1.8 * (1 - 0.0025), abs=1e-4)
    assert ledger["cash_usd"] == pytest.approx(1000 * fill["fill_price"], abs=0.01)
    assert fill["open_price"] == 1.8 and fill["fill_date"] == "2026-12-31" and fill["market_date"] == "2026-12-30"
    assert fill["overnight_gap_bps"] == pytest.approx(1000.0)     # 10% 갭 하락은 매도에 불리
    assert fill["realized_slippage_bps"] == pytest.approx(25.0, abs=3.0)


def test_buy_is_sized_at_the_open(tmp_path):
    fill = _run(tmp_path, {"TQQQ": 40.0}, {"TQQQ": 50.0})["history"][0]
    assert fill["executed_qty"] == 1250                            # 50,000달러 / 시가 40달러
    assert fill["overnight_gap_bps"] == pytest.approx(-2000.0)     # 갭 하락은 매수에 유리


def test_missing_open_waits_for_a_later_run(tmp_path):
    alloc = {"TQQQ": 50.0}
    assert _run(tmp_path, {}, alloc)["history"] == []
    assert len(_run(tmp_path, {"TQQQ": 50.0}, alloc)["history"]) == 1


def test_signal_never_fills_at_the_open_of_its_own_day(tmp_path):
    assert _run(tmp_path, {"TQQQ": 50.0}, {"TQQQ": 50.0}, session_date="2026-12-30")["history"] == []


def test_gap_up_open_is_still_bought_like_the_backtest(tmp_path):
    fill = _run(tmp_path, {"TQQQ": 55.0}, {"TQQQ": 50.0})["history"][0]
    assert fill["side"] == "BUY" and fill["overnight_gap_bps"] == pytest.approx(1000.0)


def test_requested_ibkr_gateway_mode_cannot_fabricate_submissions(tmp_path, monkeypatch):
    monkeypatch.setenv("IBKR_DRY_RUN", "false")
    monkeypatch.setenv("IBKR_GATEWAY_URL", "https://mock.invalid")
    monkeypatch.setenv("IBKR_ACCOUNT_ID", "test")
    _run(tmp_path, {}, {"TQQQ": 50.0})
    ledger = tmp_path / "ledger.json"
    before = ledger.read_bytes()
    with pytest.raises(RuntimeError, match="DRY_RUN"):
        execute_ibkr_paper_session(tmp_path / "snap.json", {"TQQQ": 50.0}, "2026-12-31", ledger_path=ledger)
    assert ledger.read_bytes() == before


def test_damaged_ibkr_ledger_cannot_reset_portfolio(tmp_path):
    ledger = tmp_path / "ledger.json"
    ledger.write_text('{"history":')
    with pytest.raises(ValueError):
        _run(tmp_path, {"TQQQ": 50.0}, {"TQQQ": 50.0})
    assert ledger.read_text() == '{"history":'
