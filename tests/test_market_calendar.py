"""거래소 달력: 날짜가 바뀌는 휴장일과 조기 마감일에도 장중 여부를 정확히 안다."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from usuk_quant.scheduler.market_clock import get_market_clock_status, is_market_open


def _utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


@pytest.mark.parametrize("code, when, expected", [
    ("XNYS", _utc(2027, 1, 18, 15, 0), False),    # 마틴 루서 킹 데이
    ("XNYS", _utc(2027, 1, 19, 15, 0), True),
    ("XNYS", _utc(2026, 11, 27, 17, 59), True),   # 추수감사절 다음 날 13:00 조기 마감
    ("XNYS", _utc(2026, 11, 27, 18, 1), False),
    ("XNYS", _utc(2026, 7, 1, 13, 31), True),     # 서머타임 09:31
    ("XNYS", _utc(2026, 12, 28, 14, 29), False),  # 겨울 09:29
    ("XLON", _utc(2026, 12, 28, 10, 0), False),   # 박싱데이 대체 휴일
    ("XLON", _utc(2026, 12, 29, 10, 0), True),
])
def test_regular_session_hours(code, when, expected):
    assert is_market_open(code, when) is expected


def test_market_clock_knows_moving_holidays():
    clock = get_market_clock_status(_utc(2026, 12, 28, 10, 0))
    assert not clock.uk_open and clock.research_allowed
    assert not get_market_clock_status(_utc(2027, 1, 18, 18, 0)).us_open


def test_market_clock_keeps_its_safety_buffer_around_the_session():
    assert get_market_clock_status(_utc(2026, 12, 29, 7, 50)).uk_open       # 개장 10분 전
    assert get_market_clock_status(_utc(2026, 12, 29, 21, 10)).us_open      # 마감 10분 후
    assert not get_market_clock_status(_utc(2026, 12, 29, 21, 20)).us_open


@pytest.mark.parametrize("now", [_utc(2026, 12, 29, 10, 0), _utc(2026, 12, 29, 3, 0), _utc(2026, 12, 26, 14, 0)])
def test_market_clock_text_reports_market_state_only(now):
    # 연구 세션이 없어졌으므로 연구를 막거나 허용한다는 안내가 나오면 안 된다 (DECISIONS 14번)
    text = str(get_market_clock_status(now).to_dict().get("next_transition_hint", "")) + get_market_clock_status(now).reason
    assert "연구" not in text and "TRADE_ONLY" not in text
