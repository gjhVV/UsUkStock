"""DST-aware US (NYSE/NASDAQ) + UK (LSE) Market Clock & Trade/Research Mutex.

Enforces strict separation between live trading and autonomous AI research:
- TRADE_ONLY    : Active whenever EITHER London (LSE) OR New York (NYSE/NASDAQ)
                  is in regular session or within pre/post-market safety buffer.
                  Heavy evolution / research loops MUST pause so 100% focus stays
                  on frozen Champion execution and risk monitoring.
- RESEARCH_LOOP : Active during off-hours (after US close until LSE pre-market),
                  full weekends (Fri post-close -> Mon pre-open), and major
                  shared market holidays.

Uses Python 3.12 stdlib `zoneinfo` (zero external dependencies).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, time, timezone
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

TZ_LONDON = ZoneInfo("Europe/London")
TZ_NEW_YORK = ZoneInfo("America/New_York")
TZ_SEOUL = ZoneInfo("Asia/Seoul")

# Regular trading hours with pre-market freeze & post-close settlement buffers
UK_FREEZE_START = time(7, 45)   # 15 min before LSE 08:00 open
UK_FREEZE_END = time(16, 40)    # 10 min after LSE 16:30 close
US_FREEZE_START = time(9, 15)   # 15 min before US 09:30 open
US_FREEZE_END = time(16, 15)    # 15 min after US 16:00 close

# Fixed-date full-day holidays shared/major for US & UK exchanges (month, day)
FIXED_HOLIDAYS_US = {(1, 1), (7, 4), (12, 25)}
FIXED_HOLIDAYS_UK = {(1, 1), (12, 25), (12, 26)}


@dataclass(frozen=True)
class MarketClockStatus:
    mode: str                 # "TRADE_ONLY" | "RESEARCH_LOOP"
    research_allowed: bool
    us_open: bool
    uk_open: bool
    utc_iso: str
    kst_iso: str
    ny_local: str
    london_local: str
    reason: str
    next_transition_hint: str

    def to_dict(self) -> dict:
        return asdict(self)


def _is_in_window(local_dt: datetime, start_t: time, end_t: time, fixed_holidays: set[Tuple[int, int]]) -> bool:
    if local_dt.weekday() >= 5:  # Saturday (5) or Sunday (6)
        return False
    if (local_dt.month, local_dt.day) in fixed_holidays:
        return False
    cur_t = local_dt.time().replace(tzinfo=None)
    return start_t <= cur_t <= end_t


def get_market_clock_status(now_utc: Optional[datetime] = None) -> MarketClockStatus:
    """Return deterministic MarketClock mutex status for a given UTC instant."""
    utc_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ny_dt = utc_dt.astimezone(TZ_NEW_YORK)
    ldn_dt = utc_dt.astimezone(TZ_LONDON)
    kst_dt = utc_dt.astimezone(TZ_SEOUL)

    uk_open = _is_in_window(ldn_dt, UK_FREEZE_START, UK_FREEZE_END, FIXED_HOLIDAYS_UK)
    us_open = _is_in_window(ny_dt, US_FREEZE_START, US_FREEZE_END, FIXED_HOLIDAYS_US)

    if uk_open or us_open:
        active = []
        if uk_open:
            active.append("영국 LSE")
        if us_open:
            active.append("미국 NYSE/NASDAQ")
        mode = "TRADE_ONLY"
        research_allowed = False
        reason = f"{' · '.join(active)} 정규장(동결 버퍼 포함) 진행 중 — 연구 엔진 정지, 매매 100% 집중"
        hint = "미국 정규장 마감(16:15 NY) 이후 자동으로 RESEARCH_LOOP 전환"
    else:
        mode = "RESEARCH_LOOP"
        research_allowed = True
        if ny_dt.weekday() >= 5 and ldn_dt.weekday() >= 5:
            reason = "주말 양 시장 휴장 — 24시간 심층 연구·자가진화 모드 활성"
            hint = "월요일 LSE 개장 15분 전(07:45 London) 자동 정지 및 Champion 동결"
        else:
            reason = "미국·영국 양 시장 장외 시간 — 자율 연구·검증·메모리 학습 활성"
            hint = "다음 LSE 개장 15분 전(07:45 London) 자동 TRADE_ONLY 전환"

    return MarketClockStatus(
        mode=mode,
        research_allowed=research_allowed,
        us_open=us_open,
        uk_open=uk_open,
        utc_iso=utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        kst_iso=kst_dt.strftime("%Y-%m-%d %H:%M KST"),
        ny_local=ny_dt.strftime("%Y-%m-%d %H:%M %Z"),
        london_local=ldn_dt.strftime("%Y-%m-%d %H:%M %Z"),
        reason=reason,
        next_transition_hint=hint,
    )
