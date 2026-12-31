"""The simulated IBKR ledger may only record fills for exchanges that are actually open."""
from __future__ import annotations

import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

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
