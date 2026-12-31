"""Yahoo Finance daily OHLCV collector with disk caching, adjustment, and data-quality guards."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import requests

from usuk_quant.config import BENCHMARK_TICKERS, CACHE_DIR, EVOLUTION_POLICY, TARGET_ASSETS

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _safe_cache_name(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace(".", "_") + ".json"


def _to_unix(date_str: str) -> int:
    dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def fetch_yahoo_ohlcv(
    ticker: str,
    start_date: str = EVOLUTION_POLICY["history_start"],
    cache_dir: Path = CACHE_DIR,
    cache_ttl_hours: float = 12.0,
    force_refresh: bool = False,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch split- and dividend-adjusted daily OHLCV DataFrame from Yahoo Finance v8 API.

    Returns a DataFrame indexed by pd.DatetimeIndex (tz-naive UTC date) with columns:
    ['open', 'high', 'low', 'close', 'raw_close', 'volume', 'is_synthetic']
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / _safe_cache_name(ticker)

    if not force_refresh and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_hours <= cache_ttl_hours:
            cached = _load_cached_df(cache_path)
            if cached is not None and not cached.empty:
                return cached

    period1 = _to_unix(start_date)
    period2 = int((datetime.now(timezone.utc) + timedelta(days=2)).timestamp())
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        f"?period1={period1}&period2={period2}&interval=1d&events=div,split"
    )
    sess = session or requests.Session()
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    last_err: Optional[Exception] = None
    payload = None
    for attempt in range(3):
        try:
            resp = sess.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))

    if payload is None:
        # Fallback to stale cache if available
        if cache_path.exists():
            cached = _load_cached_df(cache_path)
            if cached is not None and not cached.empty:
                return cached
        raise RuntimeError(f"Failed to fetch Yahoo Finance data for {ticker}: {last_err}")

    df = parse_yahoo_chart_payload(payload, ticker=ticker)
    if df.empty:
        raise RuntimeError(f"Empty OHLCV series returned for {ticker}")

    _save_cached_df(cache_path, ticker, df)
    return df


def parse_yahoo_chart_payload(payload: dict, ticker: str = "") -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON into a clean adjusted daily OHLCV DataFrame."""
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return pd.DataFrame()
    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = (indicators.get("quote") or [{}])[0]
    adj_list = (indicators.get("adjclose") or [{}])[0].get("adjclose")

    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    volumes = quotes.get("volume") or []

    # Yahoo can blank the newest close for hours after the session while still quoting that day's last price
    meta = res.get("meta") or {}
    last_price, last_price_ts = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    utc_date = lambda t: datetime.fromtimestamp(int(t), tz=timezone.utc).date()

    rows = []
    for i, ts in enumerate(timestamps):
        c = closes[i] if i < len(closes) else None
        if c is None and i == len(timestamps) - 1 and last_price_ts and utc_date(ts) == utc_date(last_price_ts):
            c = last_price
        if c is None or not math.isfinite(float(c)) or float(c) <= 0:
            continue
        c = float(c)
        adj_c = (
            float(adj_list[i])
            if (adj_list is not None and i < len(adj_list) and adj_list[i] is not None and math.isfinite(float(adj_list[i])) and float(adj_list[i]) > 0)
            else c
        )
        ratio = adj_c / c

        o = float(opens[i]) if (i < len(opens) and opens[i] is not None and math.isfinite(float(opens[i])) and float(opens[i]) > 0) else c
        h = float(highs[i]) if (i < len(highs) and highs[i] is not None and math.isfinite(float(highs[i])) and float(highs[i]) > 0) else max(o, c)
        l = float(lows[i]) if (i < len(lows) and lows[i] is not None and math.isfinite(float(lows[i])) and float(lows[i]) > 0) else min(o, c)
        v = float(volumes[i]) if (i < len(volumes) and volumes[i] is not None and math.isfinite(float(volumes[i])) and float(volumes[i]) >= 0) else 0.0

        # Apply consistent split/dividend adjustment to OHLC
        ao = o * ratio
        ah = max(h * ratio, ao, adj_c)
        al = min(l * ratio, ao, adj_c)

        dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append(
            {
                "date": dt_str,
                "open": ao,
                "high": ah,
                "low": al,
                "close": adj_c,
                "raw_close": c,
                "volume": v,
                "is_synthetic": False,
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Deduplicate same trading day (keep latest tick)
    df = df.drop_duplicates(subset=["date"], keep="last")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    # Guard against single-tick corrupted quotes (e.g. >300% spike that reverts next day)
    df = _clean_extreme_bad_ticks(df, ticker=ticker)
    return df


def parse_session_open(payload: dict, session_date: str) -> Optional[float]:
    """Raw traded open of `session_date`, or None. Never substitutes another price for a missing open."""
    res = ((payload.get("chart") or {}).get("result") or [{}])[0]
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    for ts, open_px, volume in zip(res.get("timestamp") or [], quote.get("open") or [], quote.get("volume") or []):
        if datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%Y-%m-%d") != session_date:
            continue
        # Yahoo repeats the previous price as "open" on bars without a trade
        return float(open_px) if open_px and volume else None
    return None


def fetch_session_open(ticker: str, session_date: str) -> Optional[float]:
    """Today's official open from Yahoo (uncached); None when it is not available yet."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=5d&interval=1d"
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, timeout=15)
        resp.raise_for_status()
        return parse_session_open(resp.json(), session_date)
    except (requests.RequestException, ValueError) as exc:
        print(f"{ticker} 시가 조회 실패: {exc}")
        return None


def _clean_extreme_bad_ticks(df: pd.DataFrame, ticker: str = "") -> pd.DataFrame:
    """Repair isolated single-bar Yahoo bad ticks (e.g. 10x price typo that immediately reverts)."""
    if len(df) < 5:
        return df
    out = df.copy()
    closes = out["close"].to_numpy(dtype=float, copy=True)
    for i in range(1, len(closes) - 1):
        prev_c, cur_c, next_c = closes[i - 1], closes[i], closes[i + 1]
        if prev_c <= 0 or next_c <= 0:
            continue
        r1 = abs(cur_c / prev_c - 1.0)
        r2 = abs(next_c / cur_c - 1.0)
        r_skip = abs(next_c / prev_c - 1.0)
        # Isolated >85% jump that immediately snaps back near prev_c
        if r1 > 0.85 and r2 > 0.45 and r_skip < 0.35:
            interp = 0.5 * (prev_c + next_c)
            scale = interp / cur_c
            out.iloc[i, out.columns.get_loc("open")] *= scale
            out.iloc[i, out.columns.get_loc("high")] *= scale
            out.iloc[i, out.columns.get_loc("low")] *= scale
            out.iloc[i, out.columns.get_loc("close")] = interp
            closes[i] = interp
    return out


def _save_cached_df(cache_path: Path, ticker: str, df: pd.DataFrame) -> None:
    records = {
        "ticker": ticker,
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "open": [round(float(x), 6) for x in df["open"]],
        "high": [round(float(x), 6) for x in df["high"]],
        "low": [round(float(x), 6) for x in df["low"]],
        "close": [round(float(x), 6) for x in df["close"]],
        "raw_close": [round(float(x), 6) for x in df["raw_close"]],
        "volume": [float(x) for x in df["volume"]],
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(records, f)


def _load_cached_df(cache_path: Path) -> Optional[pd.DataFrame]:
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        dates = pd.to_datetime(rec["dates"])
        df = pd.DataFrame(
            {
                "open": np.asarray(rec["open"], dtype=float),
                "high": np.asarray(rec["high"], dtype=float),
                "low": np.asarray(rec["low"], dtype=float),
                "close": np.asarray(rec["close"], dtype=float),
                "raw_close": np.asarray(rec["raw_close"], dtype=float),
                "volume": np.asarray(rec["volume"], dtype=float),
                "is_synthetic": False,
            },
            index=dates,
        )
        df.index.name = "date"
        return df.sort_index()
    except Exception:
        return None


def fetch_all_market_data(
    tickers: Optional[Iterable[str]] = None,
    force_refresh: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> Dict[str, pd.DataFrame]:
    """Fetch all target US/UK leveraged ETFs and macro benchmarks."""
    if tickers is None:
        all_tickers = [a.ticker for a in TARGET_ASSETS] + list(BENCHMARK_TICKERS)
    else:
        all_tickers = list(tickers)

    # Preserve order while deduplicating
    unique_tickers = list(dict.fromkeys(all_tickers))
    sess = requests.Session()
    data: Dict[str, pd.DataFrame] = {}
    for t in unique_tickers:
        data[t] = fetch_yahoo_ohlcv(
            t,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
            session=sess,
        )
    return data
