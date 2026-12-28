"""Unit tests for MarketClock Mutex, UCB1 Research Memory, Deflated OOS Hurdle & Off-Hours Researcher."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from usuk_quant.evolution.continuous_researcher import run_offhours_research_session
from usuk_quant.evolution.research_memory import (
    RESEARCH_ARMS,
    append_research_record,
    compute_deflated_calmar_hurdle,
    compute_genome_hash,
    load_research_memory,
    select_research_arm,
    summarize_research_memory,
)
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


def test_offhours_researcher_skips_automatically_when_market_is_open(tmp_path: Path):
    # Pass a live US regular-market UTC timestamp -> MUST immediately skip without running research
    res = run_offhours_research_session(
        rounds=1,
        now_utc=datetime(2026, 6, 10, 15, 30, tzinfo=timezone.utc),
        memory_path=tmp_path / "mem.jsonl",
        refresh_snapshot=False,
    )
    assert res["status"] == "SKIPPED_MARKET_OPEN"
    assert res["rounds_completed"] == 0
    assert not (tmp_path / "mem.jsonl").exists()


def test_ucb1_research_memory_and_deflated_hurdle_progression(tmp_path: Path):
    mem_path = tmp_path / "research_memory.jsonl"
    # Hurdle tightens monotonically with cumulative trials
    h0 = compute_deflated_calmar_hurdle(0)
    h20 = compute_deflated_calmar_hurdle(20)
    h100 = compute_deflated_calmar_hurdle(100)
    assert h0 < h20 < h100 <= 0.065

    # Ensure every untried arm is visited first, then UCB1 favors high-reward arm
    rows = []
    for arm in RESEARCH_ARMS:
        delta = 0.08 if arm == "micro_ai_moe" else -0.02
        verdict = "PROMOTED" if arm == "micro_ai_moe" else "KEPT_CHAMPION"
        rec = append_research_record(
            {
                "asset_key": "TQQQ",
                "arm": arm,
                "oos_calmar_delta": delta,
                "verdict": verdict,
                "genome_hash": compute_genome_hash({"arm": arm, "v": delta}),
            },
            path=mem_path,
        )
        rows.append(rec)

    loaded = load_research_memory(mem_path)
    assert len(loaded) == len(RESEARCH_ARMS)

    best_arm, focus_genes, ucb = select_research_arm("TQQQ", loaded)
    assert best_arm == "micro_ai_moe"
    assert focus_genes is not None and "pulse_ftd_boost" in focus_genes
    assert ucb > 0.0

    summary = summarize_research_memory(loaded, ["TQQQ", "SOXL"])
    assert summary["total_rounds"] == len(RESEARCH_ARMS)
    assert summary["total_promotions"] == 1
    assert summary["arm_leaderboard"][0]["arm"] == "micro_ai_moe"


def test_no_workflow_promotes_champions_on_a_schedule():
    """OOS를 반복 조회하는 진화·승격은 사람이 수동 실행할 때만 돌아야 한다 (DECISIONS 9번)."""
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    research = (workflows / "offhours_research.yml").read_text(encoding="utf-8")
    daily = (workflows / "daily_evolve.yml").read_text(encoding="utf-8")
    assert "schedule:" not in research and "workflow_dispatch:" in research
    assert "inputs.mode || 'daily'" in daily
