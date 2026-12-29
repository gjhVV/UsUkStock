"""DST-aware US (NYSE/NASDAQ) + UK (LSE) market clock.

`mode` is "TRADE_ONLY" while either regular session (plus its safety buffer) is running and
"RESEARCH_LOOP" otherwise. The names date from the retired research loop (docs/DECISIONS.md #14);
they are kept for the dashboard and no longer block anything.

Session hours, holidays and early closes come from `exchange_calendars`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

TZ_LONDON = ZoneInfo("Europe/London")
TZ_NEW_YORK = ZoneInfo("America/New_York")
TZ_SEOUL = ZoneInfo("Asia/Seoul")

# Pre-market freeze & post-close settlement buffers in minutes: (before open, after close)
UK_BUFFER_MIN = (15, 10)
US_BUFFER_MIN = (15, 15)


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

    def to_dict(self) -> dict:
        return asdict(self)


def is_market_open(exchange: str, now_utc: datetime, buffer_min: Tuple[int, int] = (0, 0)) -> bool:
    """True during the exchange's real session (holidays, early closes and DST included), widened by the buffer."""
    calendar = xcals.get_calendar(exchange)
    utc = pd.Timestamp(now_utc).tz_convert("UTC")
    # Both NYSE and LSE sessions open and close within a single UTC date
    session = utc.tz_localize(None).normalize()
    if not calendar.is_session(session):
        return False
    before, after = (pd.Timedelta(minutes=m) for m in buffer_min)
    return bool(calendar.session_open(session) - before <= utc <= calendar.session_close(session) + after)


def get_market_clock_status(now_utc: Optional[datetime] = None) -> MarketClockStatus:
    """Return deterministic MarketClock mutex status for a given UTC instant."""
    utc_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    ny_dt = utc_dt.astimezone(TZ_NEW_YORK)
    ldn_dt = utc_dt.astimezone(TZ_LONDON)
    kst_dt = utc_dt.astimezone(TZ_SEOUL)

    uk_open = is_market_open("XLON", utc_dt, UK_BUFFER_MIN)
    us_open = is_market_open("XNYS", utc_dt, US_BUFFER_MIN)

    if uk_open or us_open:
        active = []
        if uk_open:
            active.append("영국 LSE")
        if us_open:
            active.append("미국 NYSE/NASDAQ")
        mode = "TRADE_ONLY"
        research_allowed = False
        reason = f"{' · '.join(active)} 정규장(개장 전·마감 후 15분 안팎 포함) 진행 중"
    else:
        mode = "RESEARCH_LOOP"
        research_allowed = True
        if ny_dt.weekday() >= 5 and ldn_dt.weekday() >= 5:
            reason = "주말 양 시장 휴장"
        else:
            reason = "미국·영국 양 시장 장외 시간"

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
    )
