"""Unit tests for MarketClock, the archived research memory and the manual-only search rule."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.evolution.research_memory import RESEARCH_ARMS, load_research_memory, summarize_research_memory
from usuk_quant.scheduler.market_clock import get_market_clock_status


def test_market_clock_blocks_research_during_uk_and_us_live_hours():
    # Wednesday 2026-06-10 10:00 UTC -> London 11:00 BST (LSE OPEN), NY 06:00 EDT (US CLOSED) -> TRADE_ONLY
    uk_live = get_market_clock_status(datetime(2026, 6, 10, 10, 0, tzinfo=timezone.utc))
    assert uk_live.uk_open is True
    assert uk_live.us_open is False
    assert uk_live.mode == "TRADE_ONLY"
    assert uk_live.research_allowed is False

    # Wednesday 2026-06-10 18:00 UTC -> London 19:00 BST (LSE CLOSED), NY 14:00 EDT (US OPEN) -> TRADE_ONLY
    us_live = get_market_clock_status(datetime(2026, 6, 10, 18, 0, tzinfo=timezone.utc))
    assert us_live.uk_open is False
    assert us_live.us_open is True
    assert us_live.mode == "TRADE_ONLY"
    assert us_live.research_allowed is False


def test_market_clock_allows_research_during_offhours_and_weekends():
    # Thursday 2026-06-11 02:00 UTC -> London 03:00 BST (CLOSED), NY Wed 22:00 EDT (CLOSED) -> RESEARCH_LOOP
    offhours = get_market_clock_status(datetime(2026, 6, 11, 2, 0, tzinfo=timezone.utc))
    assert offhours.mode == "RESEARCH_LOOP"
    assert offhours.research_allowed is True

    # Saturday 2026-12-26 14:00 UTC -> Weekend -> RESEARCH_LOOP
    weekend = get_market_clock_status(datetime(2026, 12, 26, 14, 0, tzinfo=timezone.utc))
    assert weekend.mode == "RESEARCH_LOOP"
    assert weekend.research_allowed is True


def test_archived_research_rounds_are_still_summarised(tmp_path: Path):
    path = tmp_path / "research_memory.jsonl"
    path.write_text("\n".join(json.dumps({
        "asset_key": "TQQQ", "arm": arm, "genome_hash": arm,
        "oos_calmar_delta": 0.08 if arm == "micro_ai_moe" else -0.02,
        "verdict": "PROMOTED" if arm == "micro_ai_moe" else "KEPT_CHAMPION",
    }) for arm in RESEARCH_ARMS), encoding="utf-8")
    summary = summarize_research_memory(load_research_memory(path), ["TQQQ", "SOXL"])
    assert summary["total_rounds"] == summary["unique_genomes_tested"] == len(RESEARCH_ARMS)
    assert summary["total_promotions"] == 1
    assert summary["arm_leaderboard"][0]["arm"] == "micro_ai_moe"
    assert set(summary["per_asset_status"]) == {"TQQQ", "SOXL"}


def test_no_workflow_promotes_champions_on_a_schedule():
    """OOS를 조회하는 전략 탐색·승격은 사람이 수동 실행할 때만 돌아야 한다 (DECISIONS 9번)."""
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    searching = [p.name for p in workflows.glob("*.yml") if "evolve" in p.read_text(encoding="utf-8")]
    assert searching == ["daily_evolve.yml"]
    assert "inputs.mode || 'daily'" in (workflows / "daily_evolve.yml").read_text(encoding="utf-8")
