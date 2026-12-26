#!/usr/bin/env python3
"""Off-hours & weekend autonomous AI research runner (Option A: GitHub Actions 24/7 loop).

Automatically halts when US or UK regular markets are open (`TRADE_ONLY`), and executes
UCB1 Bandit + Deflated OOS research rounds during off-hours & weekends (`RESEARCH_LOOP`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.evolution.continuous_researcher import run_offhours_research_session  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="UsUkStock Off-Hours & Weekend Autonomous Research Engine")
    parser.add_argument("--rounds", type=int, default=2, help="Research rounds per session (default: 2)")
    parser.add_argument("--generations", type=int, default=10, help="GA generations per round (default: 10)")
    parser.add_argument("--population", type=int, default=28, help="GA population size (default: 28)")
    parser.add_argument("--force-refresh", action="store_true", help="Refresh Yahoo Finance cache")
    parser.add_argument(
        "--force-research",
        action="store_true",
        help="Override MarketClock TRADE_ONLY lock (manual dev testing only)",
    )
    args = parser.parse_args()

    result = run_offhours_research_session(
        rounds=args.rounds,
        generations=args.generations,
        population_size=args.population,
        force_refresh=args.force_refresh,
        force_research=args.force_research,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
