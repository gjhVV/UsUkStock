"""Asset universe, execution cost policies, and AI evolution guardrails for UsUkStock."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"


@dataclass(frozen=True)
class AssetSpec:
    """Metadata and execution specification for a single leveraged ETF/ETP."""

    key: str                  # Internal canonical ID (e.g., "TQQQ", "QQQ5_UK")
    ticker: str               # Yahoo Finance ticker
    display_name: str         # Human-readable label (Korean + English)
    short_label: str          # Compact badge label
    market: str               # "US" | "UK"
    exchange: str             # "NASDAQ" | "NYSE Arca" | "LSE"
    currency: str             # "USD"
    leverage: float           # Daily leverage factor (3.0, 4.0, 5.0)
    underlying: str           # 1x underlying ETF used for clean signal & synthetic extension
    alt_tickers: Tuple[str, ...]  # Related cross-listings (e.g., GBP lines)
    one_way_cost_bps: float   # Realistic commission + half-spread + slippage per side
    annual_fee_pct: float     # Management fee + margin financing spread for synthetic calibration
    airbag_trigger_pct: float | None  # LSE intraday rebalance airbag threshold on underlying
    us_signal_lag_days: int   # 0 for US (same close), 1 for UK LSE (LSE closes 4.5h before US!)
    color: str                # Signature UI accent color
    dip_weight_cap: float = 1.0  # Max weight for bear-trend dip buys (risk limit, not an evolvable gene)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alt_tickers"] = list(self.alt_tickers)
        return d


TARGET_ASSETS: Tuple[AssetSpec, ...] = (
    AssetSpec(
        key="TQQQ",
        ticker="TQQQ",
        display_name="미국 TQQQ (나스닥100 3배)",
        short_label="US TQQQ 3x",
        market="US",
        exchange="NASDAQ",
        currency="USD",
        leverage=3.0,
        underlying="QQQ",
        alt_tickers=(),
        one_way_cost_bps=10.0,
        annual_fee_pct=0.95,
        airbag_trigger_pct=None,
        us_signal_lag_days=0,
        color="#38bdf8",
    ),
    AssetSpec(
        key="SOXL",
        ticker="SOXL",
        display_name="미국 SOXL (반도체 3배)",
        short_label="US SOXL 3x",
        market="US",
        exchange="NYSE Arca",
        currency="USD",
        leverage=3.0,
        underlying="SOXX",
        alt_tickers=(),
        one_way_cost_bps=10.0,
        annual_fee_pct=0.90,
        airbag_trigger_pct=None,
        us_signal_lag_days=0,
        color="#818cf8",
        dip_weight_cap=0.30,
    ),
    AssetSpec(
        key="QQQ5_L",
        ticker="QQQ5.L",
        display_name="영국 QQQ5 (나스닥100 5배)",
        short_label="UK QQQ5 5x",
        market="UK",
        exchange="LSE",
        currency="USD",
        leverage=5.0,
        underlying="QQQ",
        alt_tickers=("5QQQ.L",),
        one_way_cost_bps=25.0,
        annual_fee_pct=0.75,
        airbag_trigger_pct=10.0,
        us_signal_lag_days=1,
        color="#f472b6",
    ),
    AssetSpec(
        key="SOXL4_L",
        ticker="SOXL.L",
        display_name="영국 SOXL 4x (반도체 4배)",
        short_label="UK SOXL 4x",
        market="UK",
        exchange="LSE",
        currency="USD",
        leverage=4.0,
        underlying="SOXX",
        alt_tickers=("SOX4.L",),
        one_way_cost_bps=25.0,
        annual_fee_pct=0.75,
        airbag_trigger_pct=12.5,
        us_signal_lag_days=1,
        color="#fb923c",
        dip_weight_cap=0.30,
    ),
    AssetSpec(
        key="SMH3_L",
        ticker="SMH3.L",
        display_name="영국 SMH3 / SOXL 3x (반도체 3배)",
        short_label="UK SMH3 3x",
        market="UK",
        exchange="LSE",
        currency="USD",
        leverage=3.0,
        underlying="SMH",
        alt_tickers=("3SMH.L", "3SEM.L"),
        one_way_cost_bps=25.0,
        annual_fee_pct=0.75,
        airbag_trigger_pct=16.67,
        us_signal_lag_days=1,
        color="#34d399",
        dip_weight_cap=0.30,
    ),
)

ASSET_BY_KEY: Dict[str, AssetSpec] = {a.key: a for a in TARGET_ASSETS}
ASSET_BY_TICKER: Dict[str, AssetSpec] = {a.ticker: a for a in TARGET_ASSETS}

# Underlying 1x ETFs + Macro Volatility/Rate Benchmarks + Cash Safe-Haven ETF
BENCHMARK_TICKERS: Tuple[str, ...] = (
    "QQQ",
    "SOXX",
    "SMH",
    "SPY",
    "^VIX",
    "^VIX3M",
    "^TNX",
    "BIL",   # 1-3M US T-Bill ETF (safe cash parking yield when Risk-Off)
    "HYG",   # High-Yield Corporate Bond ETF (credit risk appetite)
    "IEF",   # 7-10Y US Treasury ETF (credit spread benchmark)
    "TLT",   # 20+Y US Treasury ETF (safe-haven demand benchmark)
    "SQQQ",  # 3x Inverse Nasdaq-100 ETF (separate crash-switch inverse hedge lane)
    "GLD",   # SPDR Gold Shares (uncorrelated macro safe-haven diversifier)
)

# Historical stress-test windows for transparent regime analysis
STRESS_PERIODS: Tuple[Tuple[str, str, str], ...] = (
    ("2018-10-01", "2018-12-31", "2018 Q4 금리발작"),
    ("2020-02-15", "2020-05-15", "2020 코로나 급락·반등"),
    ("2022-01-01", "2022-12-31", "2022 인플레 약세장"),
    ("2023-01-01", "2024-12-31", "2023-24 AI 랠리"),
    ("2025-01-01", "2026-12-31", "2025-26 최근 실전구간"),
)

# Unified Execution & AI Evolution Guardrail Policy (inspired by stockList & ai-duo)
EVOLUTION_POLICY = {
    "history_start": "2010-01-01",
    "trading_days_per_year": 252,
    "min_rebalance_delta": 0.12,        # Ignore tiny <12% weight jitters to save fees & whipsaw
    "stoploss_guard_lookback_days": 15, # Freqtrade-style consecutive stop pause
    "stoploss_guard_max_stops": 2,
    "stoploss_guard_cooldown_days": 5,
    "ml_horizon_days": 20,              # Forward 20-trading-day Safe-Compounding Regime label
    "ml_embargo_days": 20,              # Purged walk-forward embargo gap = label horizon
    "ml_min_train_rows": 400,
    "ml_retrain_step_days": 63,         # Quarterly expanding walk-forward retrain (~3 months)
    "ml_max_brier_score": 0.25,         # Guardrail: must beat random coin flip
    "wf_oos_ratio": 0.30,               # Strictly untouched recent 30% Out-of-Sample holdout
    "wf_min_oos_trades": 3,             # Prevent lucky 1-trade overfit
    "ga_population": 28,
    "ga_generations": 10,
    "ga_elite_count": 4,
    "promotion_min_calmar_delta": 0.02, # Challenger must beat incumbent Champion meaningfully
    "promotion_max_pbo": 0.20,         # Max Probability of Backtest Overfitting of the in-sample search
}
