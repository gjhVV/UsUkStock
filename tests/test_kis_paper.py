"""Unit tests for KIS (한국투자증권) VTS paper-trading optimizer."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import requests

from usuk_quant.execution.kis_paper import (
    KISExecutionPolicy,
    KISVTSClient,
    build_rebalance_plan,
    execute_paper_plan,
)


def _mock_snapshot() -> dict:
    return {
        "schema_version": "1.0.0",
        "meta": {
            "market_date": "2026-12-24",
            "asset_order": ["TQQQ", "SOXL", "QQQ5_L"],
        },
        "assets": {
            "TQQQ": {
                "live_signal": {
                    "ticker": "TQQQ",
                    "close": 50.0,
                    "day_change_pct": 1.2,
                    "target_weight_pct": 75.0,
                    "stop_price": 42.0,
                    "action_badge": "⚡ 바닥전환 선제매수",
                    "action_tag": "EARLY_REVERSAL_BUY",
                }
            },
            "SOXL": {
                "live_signal": {
                    "ticker": "SOXL",
                    "close": 40.0,
                    "day_change_pct": -1.5,
                    "target_weight_pct": 0.0,
                    "stop_price": None,
                    "action_badge": "💵 현금 방어 (BIL)",
                    "action_tag": "BEAR_DEFENSE_CASH",
                }
            },
            "QQQ5_L": {
                "live_signal": {
                    "ticker": "QQQ5.L",
                    "close": 2.0,
                    "day_change_pct": 0.5,
                    "target_weight_pct": 25.0,
                    "stop_price": None,
                    "action_badge": "🚀 추세 매수진입",
                    "action_tag": "TREND_ENTRY",
                }
            },
        },
        "portfolios": {
            "us_core": {
                "latest_allocation_pct": {"TQQQ": 75.0, "SOXL": 0.0, "CASH_BIL": 25.0}
            },
            "master_us_uk": {
                "latest_allocation_pct": {"TQQQ": 50.0, "SOXL": 0.0, "QQQ5_L": 25.0, "CASH_BIL": 25.0}
            },
        },
    }


def test_sell_first_and_tqqq_soxl_only_routing():
    snap = _mock_snapshot()
    # Currently holding SOXL (needs full exit) and 0 TQQQ / 0 QQQ5_L
    # Even if master_us_uk is passed, UK assets (QQQ5_L) must NEVER be included in KIS orders
    holdings = {"SOXL": 1000}  # $40,000
    cash = 60000.0             # Total equity = $100,000
    policy = KISExecutionPolicy(portfolio_mode="master_us_uk", limit_buffer_bps=15.0)

    orders = build_rebalance_plan(snap, holdings, cash, policy)
    assert len(orders) == 2
    assert {o.asset_key for o in orders} == {"SOXL", "TQQQ"}
    # SELL must come before BUY so cash is freed first
    assert orders[0].side == "SELL" and orders[0].asset_key == "SOXL"
    assert orders[0].channel == "KIS_VTS" and orders[0].excd == "AMEX"
    assert orders[0].limit_price < 40.0

    assert orders[1].side == "BUY" and orders[1].asset_key == "TQQQ"
    assert orders[1].channel == "KIS_VTS" and orders[1].excd == "NASD"
    assert orders[1].limit_price > 50.0


def test_deadband_and_gap_up_guard():
    snap = _mock_snapshot()
    # TQQQ already ~74% ($74k / $100k), target is 75% -> delta 1% < 12% deadband -> 0 orders
    holdings = {"TQQQ": 1480}
    cash = 26000.0
    orders = build_rebalance_plan(snap, holdings, cash, KISExecutionPolicy(portfolio_mode="us_core"))
    assert orders == []

    # Gap-up > 6% blocks fresh buy unless DIP_SNIPER_BUY
    snap["assets"]["TQQQ"]["live_signal"]["day_change_pct"] = 7.5
    orders_gap = build_rebalance_plan(snap, {}, 100000.0, KISExecutionPolicy(portfolio_mode="us_core"))
    assert orders_gap == []


def test_dry_run_execution_and_idempotency(tmp_path: Path):
    snap_path = tmp_path / "snap.json"
    ledger_path = tmp_path / "ledger.json"
    snap_path.write_text(json.dumps(_mock_snapshot()), encoding="utf-8")

    policy = KISExecutionPolicy(portfolio_mode="us_core", initial_capital_usd=100000.0, dry_run=True)
    res1 = execute_paper_plan(snapshot_path=snap_path, ledger_path=ledger_path, policy=policy)
    assert res1["mode"] == "DRY_RUN"
    assert res1["holdings"]["TQQQ"] > 0
    assert res1["cash_usd"] >= 0.0
    assert res1["orders"][0]["status"] == "SIMULATED_DRY_RUN"

    # Re-running on same market_date must be idempotent (0 duplicate fills)
    res2 = execute_paper_plan(snapshot_path=snap_path, ledger_path=ledger_path, policy=policy)
    assert res2["holdings"] == res1["holdings"]
    assert res2["cash_usd"] == res1["cash_usd"]


class _FakeVTS:
    """잔고만 돌려주고 주문을 기록하는 모의 한투 클라이언트."""

    is_configured = True

    def __init__(self, cash: float, holdings: dict):
        self.balance = (cash, holdings)
        self.sent = []

    def fetch_us_balance(self):
        return self.balance

    def fetch_buying_power(self, ticker, excd, limit_price):
        return self.balance[0]

    def fetch_us_orders(self, start, end):
        return []

    def place_us_order(self, **order):
        self.sent.append(order)
        return {"rt_cd": "0", "msg1": "ok"}


OPEN = datetime(2026, 12, 28, 14, 40, tzinfo=timezone.utc)    # 뉴욕 09:40
CLOSED = datetime(2026, 12, 28, 23, 55, tzinfo=timezone.utc)  # 뉴욕 18:55


def _run_live(tmp_path: Path, client: _FakeVTS, now: datetime):
    snap_path = tmp_path / "snap.json"
    snap_path.write_text(json.dumps(_mock_snapshot()), encoding="utf-8")
    return execute_paper_plan(
        snapshot_path=snap_path, ledger_path=tmp_path / "ledger.json",
        policy=KISExecutionPolicy(dry_run=False), client=client, now_utc=now,
    )


@pytest.mark.parametrize("now", (OPEN, CLOSED))
def test_empty_vts_account_fails_without_touching_the_ledger(tmp_path: Path, now):
    client = _FakeVTS(0.0, {})
    with pytest.raises(RuntimeError, match="잔고"):
        _run_live(tmp_path, client, now)
    assert client.sent == []
    assert not (tmp_path / "ledger.json").exists()


def test_fully_invested_account_with_zero_cash_is_not_a_failure(tmp_path: Path):
    res = _run_live(tmp_path, _FakeVTS(0.0, {"TQQQ": 100}), OPEN)
    assert res["orders"][0]["side"] == "SELL"  # 100% → 목표 75%


def test_no_orders_are_sent_while_the_us_market_is_closed(tmp_path: Path):
    client = _FakeVTS(100000.0, {})
    res = _run_live(tmp_path, client, CLOSED)
    assert client.sent == []
    assert res["orders"][0]["status"] == "SKIPPED_MARKET_CLOSED"
    assert res["cash_usd"] == 100000.0 and res["holdings"].get("TQQQ", 0) == 0
    # 건너뛴 주문은 다음 장중 실행에서 그대로 나간다
    assert _run_live(tmp_path, client, OPEN)["orders"][0]["status"] == "SUBMITTED_KIS_VTS"
    assert len(client.sent) == 1


def test_no_orders_are_sent_on_a_us_holiday(tmp_path: Path):
    client = _FakeVTS(100000.0, {})
    res = _run_live(tmp_path, client, datetime(2027, 1, 18, 15, 0, tzinfo=timezone.utc))
    assert client.sent == []
    assert res["orders"][0]["status"] == "SKIPPED_MARKET_CLOSED"


class _RejectingVTS(_FakeVTS):
    """지정한 방향의 주문을 거절하는 모의 한투 클라이언트 (HTTP 200 + rt_cd != "0")."""

    def __init__(self, cash: float, holdings: dict, reject: str):
        super().__init__(cash, holdings)
        self.reject = reject

    def place_us_order(self, **order):
        super().place_us_order(**order)
        if order["side"] == self.reject:
            return {"rt_cd": "1", "msg1": "주문가능금액이 부족합니다."}
        return {"rt_cd": "0", "msg1": "ok"}


def test_rejected_order_is_recorded_as_rejected_and_retried(tmp_path: Path):
    res = _run_live(tmp_path, _RejectingVTS(100000.0, {}, "BUY"), OPEN)
    assert res["orders"][0]["status"] == "REJECTED_KIS_VTS"
    assert res["orders"][0]["executed_qty"] == 0
    assert res["orders"][0]["broker_msg"] == "주문가능금액이 부족합니다."
    assert res["cash_usd"] == 100000.0 and res["holdings"].get("TQQQ", 0) == 0
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert [h["status"] for h in ledger["history"]] == ["REJECTED_KIS_VTS"]
    # 거절된 주문은 처리 완료로 치지 않으므로 다음 실행에서 다시 나간다
    assert _run_live(tmp_path, _FakeVTS(100000.0, {}), OPEN)["orders"][0]["status"] == "SUBMITTED_KIS_VTS"


def test_buy_is_never_sent_beyond_the_cash_left_by_a_rejected_sell(tmp_path: Path):
    client = _RejectingVTS(1000.0, {"SOXL": 1000}, "SELL")
    res = _run_live(tmp_path, client, OPEN)
    sell, buy = res["orders"]
    assert sell["status"] == "REJECTED_KIS_VTS" and res["holdings"]["SOXL"] == 1000
    sent_buy = [o for o in client.sent if o["side"] == "BUY"][0]
    assert sent_buy["qty"] == buy["submitted_qty"]
    assert buy["executed_qty"] == 0
    assert sent_buy["qty"] * sent_buy["limit_price"] <= 1000.0


def test_unaffordable_order_is_not_sent(tmp_path: Path):
    client = _RejectingVTS(10.0, {"SOXL": 1000}, "SELL")
    res = _run_live(tmp_path, client, OPEN)
    assert res["orders"][1]["status"] == "SKIPPED_INSUFFICIENT_CASH"
    assert [o["side"] for o in client.sent] == ["SELL"]


@pytest.mark.parametrize("body, raises", (({"rt_cd": "1", "msg1": "거절"}, False), ({}, True)))
def test_http_error_with_a_kis_verdict_is_a_rejection(monkeypatch, body, raises):
    class Resp:
        ok = False

        def json(self):
            return body

        def raise_for_status(self):
            raise requests.HTTPError("500")

    client = KISVTSClient(app_key="k", app_secret="s", account_no="12345678-01")
    monkeypatch.setattr(client, "_headers", lambda *a, **k: {})
    monkeypatch.setattr(client, "_hashkey", lambda b: "")
    monkeypatch.setattr(requests, "post", lambda *a, **k: Resp())
    order = dict(ticker="TQQQ", excd="NASD", side="BUY", qty=1, limit_price=50.0)
    if raises:
        with pytest.raises(requests.HTTPError):
            client.place_us_order(**order)
    else:
        assert client.place_us_order(**order)["rt_cd"] == "1"


def test_accepted_without_a_fill_does_not_create_shares_or_consume_cash(tmp_path):
    client = _FakeVTS(100_000, {})
    result = _run_live(tmp_path, client, OPEN)
    buy = result["orders"][0]
    assert buy["executed_qty"] == 0
    assert buy["submitted_qty"] == client.sent[0]["qty"] > 0
    assert result["cash_usd"] == 100_000 and result["holdings"]["TQQQ"] == 0
    assert result["reserved_cash_usd"] == pytest.approx(buy["submitted_qty"] * buy["limit_price"])
    _run_live(tmp_path, client, OPEN)
    assert len(client.sent) == 1


def test_unfilled_sale_cannot_fund_a_buy(tmp_path):
    client = _FakeVTS(1000, {"SOXL": 1000})
    result = _run_live(tmp_path, client, OPEN)
    assert result["cash_usd"] == 1000 and result["holdings"]["SOXL"] == 1000
    assert [order["side"] for order in client.sent] == ["SELL"]
    assert result["orders"][1]["status"] == "SKIPPED_PENDING_SELL"


@pytest.mark.parametrize("invalid", ["{", "null", "{}", '{"history":[],"cash_usd":1000,"holdings":{}}'])
def test_unreadable_ledger_blocks_orders_and_keeps_original(tmp_path, invalid):
    path = tmp_path / "ledger.json"
    path.write_text(invalid)
    client = _FakeVTS(100_000, {})
    with pytest.raises(ValueError):
        _run_live(tmp_path, client, OPEN)
    assert not client.sent and path.read_text() == invalid


class _LostReply(_FakeVTS):
    def place_us_order(self, **order):
        super().place_us_order(**order)
        if len(self.sent) == 1:
            raise TimeoutError("accepted, reply lost")
        return {"rt_cd": "0"}


def test_timeout_blocks_retry_even_after_restart_and_empty_order_query(tmp_path):
    first = _LostReply(100_000, {})
    with pytest.raises(TimeoutError):
        _run_live(tmp_path, first, OPEN)
    restarted = _FakeVTS(100_000, {})
    _run_live(tmp_path, restarted, OPEN)
    assert not restarted.sent
    assert len(first.sent) == 1
    row = json.loads((tmp_path / "ledger.json").read_text())["history"][0]
    assert row["status"] == "UNKNOWN_KIS_VTS" and row["executed_qty"] == 0


def _broker_row(qty, filled, remaining, status, number="0000123456"):
    return {
        "ord_dt": "20261228", "odno": number, "pdno": "TQQQ", "sll_buy_dvsn_cd": "02",
        "ft_ord_qty": str(qty), "ft_ord_unpr3": "50.0800", "ft_ccld_qty": str(filled),
        "ft_ccld_unpr3": "49.99", "nccs_qty": str(remaining), "prcs_stat_name": status,
    }


def test_partial_fill_is_cumulative_cancel_releases_only_unfilled_reserve(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    monkeypatch.setattr(client, "fetch_buying_power", lambda *args: 5008.0)
    _run_live(tmp_path, client, OPEN)
    assert client.sent[0]["qty"] == 100
    client.balance = (98_000.4, {"TQQQ": 40})
    rows = [_broker_row(100, 40, 60, "부분체결")]
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: rows)
    ledger = tmp_path / "ledger.json"
    for _ in range(2):
        result = _run_live(tmp_path, client, OPEN)
        order, = json.loads(ledger.read_text())["history"]
        assert order["status"] == "PARTIALLY_FILLED_KIS_VTS"
        assert order["executed_qty"] == 40 and order["fill_price"] == 49.99
        assert result["holdings"]["TQQQ"] == 40 and result["cash_usd"] == 98_000.4
        assert result["reserved_cash_usd"] == 3004.8
    rows[:] = [_broker_row(100, 40, 0, "취소완료")]
    result = _run_live(tmp_path, client, OPEN)
    order, = json.loads(ledger.read_text())["history"]
    assert order["status"] == "CANCELLED_KIS_VTS" and order["executed_qty"] == 40
    assert result["reserved_cash_usd"] == 0 and result["holdings"]["TQQQ"] == 40
    assert len(client.sent) == 1


def test_lost_reply_unique_fill_is_recovered_without_a_second_order(tmp_path, monkeypatch):
    client = _LostReply(100_000, {})
    with pytest.raises(TimeoutError):
        _run_live(tmp_path, client, OPEN)
    qty = client.sent[0]["qty"]
    rows = [_broker_row(qty, qty, 0, "체결")]
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: rows)
    client.balance = (25_045.0, {"TQQQ": qty})
    result = _run_live(tmp_path, client, OPEN)
    order, = json.loads((tmp_path / "ledger.json").read_text())["history"]
    assert order["status"] == "FILLED_KIS_VTS" and order["executed_qty"] == qty
    assert result["reserved_cash_usd"] == 0 and len(client.sent) == 1


def test_unmatched_ambiguous_or_regressing_reports_cannot_release_a_hold(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    _run_live(tmp_path, client, OPEN)
    qty = client.sent[0]["qty"]
    rows = [_broker_row(qty, qty, 0, "체결"), _broker_row(qty, qty, 0, "체결", "99")]
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: rows)
    assert _run_live(tmp_path, client, OPEN)["orders"][0]["status"] == "SKIPPED_PENDING_ORDER"
    rows[:] = [_broker_row(qty, 10, qty-10, "부분체결")]
    _run_live(tmp_path, client, OPEN)
    rows[:] = [_broker_row(qty, qty, 0, "체결", "999999")]
    assert _run_live(tmp_path, client, OPEN)["reserved_cash_usd"] == round((qty-10)*50.08, 2)
    rows[:] = [_broker_row(qty, 5, qty-5, "부분체결")]
    with pytest.raises(ValueError):
        _run_live(tmp_path, client, OPEN)
    assert len(client.sent) == 1


def test_zero_buying_power_beats_positive_deposit(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    monkeypatch.setattr(client, "fetch_buying_power", lambda *args: 0.0)
    assert _run_live(tmp_path, client, OPEN)["orders"][0]["status"] == "SKIPPED_INSUFFICIENT_CASH"
    assert not client.sent


def test_buy_reservations_cap_multiple_buys(tmp_path, monkeypatch):
    snap = _mock_snapshot()
    snap["portfolios"]["us_core"]["latest_allocation_pct"]["SOXL"] = 75
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(snap))
    client = _FakeVTS(100_000, {})
    result = execute_paper_plan(path, tmp_path / "ledger.json", KISExecutionPolicy(dry_run=False), client, OPEN)
    assert len(client.sent) == 2
    assert sum(o["qty"] * o["limit_price"] for o in client.sent) <= 100_000
    assert result["cash_usd"] == 100_000 and result["reserved_cash_usd"] <= 100_000


def test_ambiguous_response_does_not_count_as_a_rejection(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    monkeypatch.setattr(client, "place_us_order", lambda **kwargs: {"msg1": "no verdict"})
    with pytest.raises(RuntimeError, match="미확인"):
        _run_live(tmp_path, client, OPEN)
    client = _FakeVTS(100_000, {})
    _run_live(tmp_path, client, OPEN)
    assert not client.sent


def test_order_history_api_pages_and_vts_filters(monkeypatch):
    from types import SimpleNamespace

    client = KISVTSClient("key", "secret", "1234567801")
    client._token = "dummy"
    requests_seen = []

    def get(url, headers, params, **kw):
        assert url.endswith("/inquire-ccnl")
        requests_seen.append((headers, params))
        page = len(requests_seen)
        return SimpleNamespace(
            raise_for_status=lambda: None, headers={"tr_cont": "M" if page == 1 else "D"},
            json=lambda: {"rt_cd": "0", "output": [{"page": page}], "ctx_area_fk200": "F", "ctx_area_nk200": "N"},
        )

    monkeypatch.setattr(requests, "get", get)
    assert client.fetch_us_orders("2026-12-28", "2026-12-29") == [{"page": 1}, {"page": 2}]
    headers, params = requests_seen[0]
    assert headers["tr_id"] == "VTTS3035R"
    assert params["ORD_STRT_DT"] == "20261228" and params["ORD_END_DT"] == "20261229"
    assert params["PDNO"] == params["OVRS_EXCG_CD"] == params["ODNO"] == ""
    assert params["CCLD_NCCS_DVSN"] == params["SLL_BUY_DVSN"] == "00"
    assert requests_seen[1][0]["tr_cont"] == "N" and requests_seen[1][1]["CTX_AREA_NK200"] == "N"


def test_stale_or_corrupt_balance_cannot_be_interpreted_as_zero_positions(monkeypatch):
    from types import SimpleNamespace

    client = KISVTSClient("key", "secret", "1234567801")
    client._token = "dummy"
    response = SimpleNamespace(raise_for_status=lambda: None, headers={}, json=lambda: {"rt_cd": "1"})
    monkeypatch.setattr(requests, "get", lambda *args, **kw: response)
    with pytest.raises(RuntimeError):
        client.fetch_us_balance()
    response.json = lambda: {"rt_cd": "0", "output1": [], "output2": {"frcr_dncl_amt_2": "1000"}}
    response.headers["tr_cont"] = "F"
    with pytest.raises(RuntimeError):
        client.fetch_us_balance()
    response.headers.clear()
    assert client.fetch_us_balance() == (1000.0, {})
    response.json = lambda: {"rt_cd": "0", "output": {"ovrs_ord_psbl_amt": "0", "ord_psbl_frcr_amt": "2000"}}
    assert client.fetch_buying_power("SOXL", "AMEX", 50) == 0


def test_sale_releases_a_buy_only_after_broker_fill_and_cash_refresh(tmp_path, monkeypatch):
    client = _FakeVTS(1000, {"SOXL": 1000})
    _run_live(tmp_path, client, OPEN)
    row = {**_broker_row(1000, 1000, 0, "체결"), "sll_buy_dvsn_cd": "01",
           "pdno": "SOXL", "ft_ord_unpr3": "39.94", "ft_ccld_unpr3": "39.95"}
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: [row])
    client.balance = (40_950, {})
    result = _run_live(tmp_path, client, OPEN)
    assert [order["side"] for order in client.sent] == ["SELL", "BUY"]
    assert result["holdings"]["SOXL"] == 0 and result["cash_usd"] == 40_950
    assert 1000 < result["reserved_cash_usd"] <= 40_950


def test_broker_order_number_is_matched_without_exposing_response(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    monkeypatch.setattr(client, "place_us_order", lambda **kwargs: {
        "rt_cd": "0", "output": {"ODNO": "0000123456"}, "msg1": "private message",
    })
    buy = _run_live(tmp_path, client, OPEN)["orders"][0]
    path = tmp_path / "ledger.json"
    assert "0000123456" not in path.read_text() and "private message" not in path.read_text()
    rows = [_broker_row(buy["qty"], buy["qty"], 0, "체결", "777")]
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: rows)
    _run_live(tmp_path, client, OPEN)
    assert json.loads(path.read_text())["history"][0]["executed_qty"] == 0
    rows.append(_broker_row(buy["qty"], buy["qty"], 0, "체결", "123456"))
    client.balance = (25_045.0, {"TQQQ": buy["qty"]})
    _run_live(tmp_path, client, OPEN)
    assert json.loads(path.read_text())["history"][0]["executed_qty"] == buy["qty"]


def test_old_submission_is_not_a_fill_and_blocks_new_day_until_resolved(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps({
        "holdings": {"TQQQ": 100}, "cash_usd": 95000,
        "history": [{"market_date": "2026-12-23", "status": "SUBMITTED_KIS_VTS",
                     "ticker": "TQQQ", "asset_key": "TQQQ", "limit_price": 50.08,
                     "timestamp": "2026-12-24T15:00:00+00:00", "side": "BUY",
                     "qty": 200, "executed_qty": 100}],
        "executed_keys": ["VTS:2026-12-23:TQQQ:BUY"],
    }))
    client = _FakeVTS(100_000, {})
    res = _run_live(tmp_path, client, OPEN)
    assert not client.sent and res["reserved_cash_usd"] == 5008.0
    row, = json.loads(path.read_text())["history"]
    assert row["executed_qty"] == 0 and row["submitted_qty"] == 100
    assert row["session_date"] == "2026-12-24"


def test_snapshot_cannot_trigger_same_day_vts_order(tmp_path):
    client = _FakeVTS(100_000, {})
    res = _run_live(tmp_path, client, datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc))
    assert not client.sent and res["orders"][0]["status"] == "SKIPPED_SAME_DAY"


def test_dry_run_cannot_change_a_pending_live_order(tmp_path):
    _run_live(tmp_path, _FakeVTS(100_000, {}), OPEN)
    path = tmp_path / "ledger.json"
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="DRY_RUN"):
        execute_paper_plan(tmp_path / "snap.json", path, now_utc=OPEN)
    assert path.read_bytes() == before


def test_reconcile_tolerates_kis_whitespace_and_price_precision(tmp_path, monkeypatch):
    client = _FakeVTS(100_000, {})
    buy = _run_live(tmp_path, client, OPEN)["orders"][0]
    base_row = _broker_row(buy["qty"], buy["qty"], 0, " 체결 ")
    noisy_row = {
        **base_row,
        "ord_dt": f" {base_row['ord_dt']} ",
        "pdno": " tqqq ",
        "sll_buy_dvsn_cd": " 02 ",
        "ft_ord_unpr3": f"{buy['limit_price']:.6f}",
    }
    monkeypatch.setattr(client, "fetch_us_orders", lambda *args: [noisy_row])
    client.balance = (25_045.0, {"TQQQ": buy["qty"]})
    _run_live(tmp_path, client, OPEN)
    saved = json.loads((tmp_path / "ledger.json").read_text())["history"][0]
    assert saved["status"] == "FILLED_KIS_VTS" and saved["executed_qty"] == buy["qty"]


def test_check_vts_readonly_queries_without_orders_or_raw_odno(monkeypatch):
    from usuk_quant.execution.kis_paper import check_vts_readonly

    client = _FakeVTS(12_345.67, {"TQQQ": 10})
    monkeypatch.setattr(
        client,
        "fetch_us_orders",
        lambda start, end: [_broker_row(10, 10, 0, "체결", "000999888")],
    )
    info = check_vts_readonly(client=client, lookback_days=5, now_utc=OPEN)
    assert info["mode"] == "READONLY_CHECK"
    assert info["cash_usd"] == 12_345.67
    assert info["holdings"] == {"TQQQ": 10, "SOXL": 0}
    assert info["order_rows_checked"] == 1
    assert info["observed_statuses"] == ["체결"]
    assert not client.sent
    assert "999888" not in json.dumps(info, ensure_ascii=False)

