"""Self-Learning Research Memory, UCB1 Multi-Armed Bandit, & Deflated OOS Overfit Guard.

Records every off-hours/weekend autonomous research round into `data/research_memory.jsonl`
and feeds accumulated evidence directly back into the NEXT training cycle:
1. UCB1 Multi-Armed Bandit (`select_research_arm`):
   Prioritizes cohesive gene-block research arms that actually improved OOS Calmar in prior
   rounds while maintaining controlled exploration of under-sampled arms.
2. Deflated OOS Overfit Hurdle (`compute_deflated_calmar_hurdle`):
   Automatically tightens the OOS Calmar promotion threshold logarithmically as cumulative
   research trials grow, countering Multiple-Testing Bias (p-hacking) in 24/7 research loops.
3. Genome Hash Deduplication:
   Tracks previously evaluated challenger hashes so repeated cycles don't waste compute.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from usuk_quant.config import DATA_DIR, EVOLUTION_POLICY

RESEARCH_MEMORY_PATH = DATA_DIR / "research_memory.jsonl"

# Named cohesive research arms (each focuses GA micro-mutations on a distinct quant layer)
RESEARCH_ARMS: Dict[str, Dict[str, Any]] = {
    "micro_trend": {
        "label": "추세 앵커·히스테리시스 정밀탐색",
        "genes": ("trend_entry_buf_pct", "trend_exit_buf_pct"),
    },
    "micro_vol_vix": {
        "label": "변동성 타겟·VIX 기간구조 방어",
        "genes": ("vol_target_ann", "vol_scale_power", "vix_term_brake", "vix_panic_cut", "vol_exp_th", "vol_exp_dampen"),
    },
    "micro_osc_chop": {
        "label": "횡보 CHOP14·웨이블릿·ADX·Box2",
        "genes": ("wavelet_chop_th", "wavelet_dampen", "kalman_boost", "chop14_th", "chop14_dampen", "adx14_th", "adx14_boost", "box2_breakout_th", "box2_boost"),
    },
    "micro_sniper": {
        "label": "낙폭 스나이퍼·극단공포 반등",
        "genes": ("dip_rsi2_th", "dip_z20_th", "dip_alloc", "dip_exit_rsi2", "fg_fear_th", "fg_fear_floor"),
    },
    "micro_trim_stop": {
        "label": "과열 분할익절·ATR 스탑·금리방어",
        "genes": ("euphoria_z20_th", "euphoria_rsi14_th", "euphoria_trim_to", "fast_trim_rsi5", "fast_trim_to", "atr_trail_mult", "post_stop_days", "tnx_shock_th_bp", "tnx_shock_dampen"),
    },
    "micro_ai_moe": {
        "label": "AI 앙상블·Meta-Label·MoE·FTD",
        "genes": ("ml_weight", "meta_weight", "moe_calm_boost", "moe_stress_dampen", "pulse_ftd_boost"),
    },
    "global_explore": {
        "label": "전방위 다중블록 조합 탐색",
        "genes": None,  # Full multi-block + global exploration
    },
}


def compute_genome_hash(genome_dict: Dict[str, Any]) -> str:
    """Deterministic short hash of rounded genome parameters for deduplication."""
    norm = {
        k: (round(float(v), 3) if isinstance(v, (int, float)) else v)
        for k, v in sorted(genome_dict.items())
    }
    raw = json.dumps(norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def load_research_memory(path: Path = RESEARCH_MEMORY_PATH) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                continue
    return rows


def append_research_record(record: Dict[str, Any], path: Path = RESEARCH_MEMORY_PATH) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **record,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def compute_deflated_calmar_hurdle(
    asset_trial_count: int,
    base_hurdle: float = float(EVOLUTION_POLICY["promotion_min_calmar_delta"]),
    max_hurdle: float = 0.065,
) -> float:
    """Logarithmically tighten OOS Calmar promotion hurdle as trial count grows (anti-p-hacking)."""
    trials = max(0, int(asset_trial_count))
    hurdle = base_hurdle + 0.008 * math.log1p(trials / 10.0)
    return round(min(max_hurdle, max(base_hurdle, hurdle)), 4)


def _arm_reward(row: Dict[str, Any]) -> float:
    """Bounded continuous reward [0.0..1.5] rewarding genuine OOS Calmar gains & promotions."""
    delta = float(row.get("oos_calmar_delta", 0.0))
    verdict = str(row.get("verdict", ""))
    if verdict == "REJECTED_GUARDRAIL":
        return 0.0
    base = max(0.0, min(1.0, delta * 8.0))
    bonus = 0.50 if verdict == "PROMOTED" else (0.12 if delta > 0.0 else 0.0)
    return base + bonus


def select_research_arm(
    asset_key: str,
    memory_rows: List[Dict[str, Any]],
    exploration_c: float = 0.65,
) -> Tuple[str, Optional[Tuple[str, ...]], float]:
    """Select the next research arm for `asset_key` via UCB1 Multi-Armed Bandit.

    Untried arms are explored first in round-robin order; once every arm has >= 1 trial,
    UCB1 balances exploiting high-reward arms against exploring uncertain ones.
    Returns: (arm_name, focus_genes_tuple_or_None, ucb_score)
    """
    asset_rows = [r for r in memory_rows if r.get("asset_key") == asset_key]
    counts: Dict[str, int] = {arm: 0 for arm in RESEARCH_ARMS}
    reward_sums: Dict[str, float] = {arm: 0.0 for arm in RESEARCH_ARMS}

    for r in asset_rows:
        arm = str(r.get("arm", ""))
        if arm in counts:
            counts[arm] += 1
            reward_sums[arm] += _arm_reward(r)

    # First ensure every arm gets explored at least once per asset
    for arm in RESEARCH_ARMS:
        if counts[arm] == 0:
            return arm, RESEARCH_ARMS[arm]["genes"], 9.99

    total_n = max(1, sum(counts.values()))
    best_arm = "global_explore"
    best_ucb = -1e9
    for arm in RESEARCH_ARMS:
        n_a = counts[arm]
        mean_r = reward_sums[arm] / n_a
        ucb = mean_r + exploration_c * math.sqrt(math.log(total_n + 1.0) / n_a)
        if ucb > best_ucb:
            best_ucb = ucb
            best_arm = arm

    return best_arm, RESEARCH_ARMS[best_arm]["genes"], round(best_ucb, 3)


def seen_genome_hashes(asset_key: str, memory_rows: List[Dict[str, Any]]) -> Set[str]:
    return {
        str(r["genome_hash"])
        for r in memory_rows
        if r.get("asset_key") == asset_key and r.get("genome_hash")
    }


def summarize_research_memory(
    memory_rows: List[Dict[str, Any]],
    asset_keys: List[str],
    exploration_c: float = 0.65,
) -> Dict[str, Any]:
    """Build compact JSON summary for dashboard_snapshot.json ('research_lab')."""
    total_rounds = len(memory_rows)
    total_promotions = sum(1 for r in memory_rows if r.get("verdict") == "PROMOTED")
    unique_hashes = len({str(r.get("genome_hash", "")) for r in memory_rows if r.get("genome_hash")})

    # Per-arm global leaderboard
    arm_stats: Dict[str, Dict[str, Any]] = {
        arm: {"arm": arm, "label": info["label"], "trials": 0, "promotions": 0, "positive_hits": 0, "delta_sum": 0.0, "reward_sum": 0.0}
        for arm, info in RESEARCH_ARMS.items()
    }
    for r in memory_rows:
        arm = str(r.get("arm", ""))
        if arm not in arm_stats:
            continue
        st = arm_stats[arm]
        d = float(r.get("oos_calmar_delta", 0.0))
        st["trials"] += 1
        st["delta_sum"] += d
        st["reward_sum"] += _arm_reward(r)
        if d > 0.0:
            st["positive_hits"] += 1
        if r.get("verdict") == "PROMOTED":
            st["promotions"] += 1

    total_arm_trials = max(1, sum(s["trials"] for s in arm_stats.values()))
    leaderboard: List[Dict[str, Any]] = []
    for st in arm_stats.values():
        n_a = st["trials"]
        avg_delta = (st["delta_sum"] / n_a) if n_a > 0 else 0.0
        mean_r = (st["reward_sum"] / n_a) if n_a > 0 else 0.0
        ucb = (mean_r + exploration_c * math.sqrt(math.log(total_arm_trials + 1.0) / n_a)) if n_a > 0 else 1.5
        hit_rate = (st["positive_hits"] / n_a * 100.0) if n_a > 0 else 0.0
        leaderboard.append(
            {
                "arm": st["arm"],
                "label": st["label"],
                "trials": n_a,
                "promotions": st["promotions"],
                "hit_rate_pct": round(hit_rate, 1),
                "avg_oos_calmar_delta": round(avg_delta, 4),
                "ucb_score": round(ucb, 3),
            }
        )
    leaderboard.sort(key=lambda x: (x["ucb_score"], x["avg_oos_calmar_delta"]), reverse=True)

    hurdle_by_asset: Dict[str, Dict[str, Any]] = {}
    for k in asset_keys:
        cnt = sum(1 for r in memory_rows if r.get("asset_key") == k)
        next_arm, _, next_ucb = select_research_arm(k, memory_rows, exploration_c=exploration_c)
        hurdle_by_asset[k] = {
            "trials": cnt,
            "deflated_calmar_hurdle": compute_deflated_calmar_hurdle(cnt),
            "next_recommended_arm": next_arm,
            "next_arm_label": RESEARCH_ARMS[next_arm]["label"],
            "next_arm_ucb": next_ucb,
        }

    recent = [
        {
            "timestamp_utc": r.get("timestamp_utc", ""),
            "asset_key": r.get("asset_key", ""),
            "arm": r.get("arm", ""),
            "arm_label": RESEARCH_ARMS.get(str(r.get("arm", "")), {}).get("label", r.get("arm", "")),
            "oos_cagr_pct": r.get("oos_cagr_pct", 0.0),
            "oos_mdd_pct": r.get("oos_mdd_pct", 0.0),
            "oos_calmar": r.get("oos_calmar", 0.0),
            "oos_calmar_delta": r.get("oos_calmar_delta", 0.0),
            "deflated_hurdle": r.get("deflated_hurdle", 0.02),
            "verdict": r.get("verdict", "KEPT_CHAMPION"),
            "genome_hash": r.get("genome_hash", ""),
        }
        for r in memory_rows[-60:][::-1]
    ]

    promotions_log = [
        {
            "timestamp_utc": r.get("timestamp_utc", ""),
            "asset_key": r.get("asset_key", ""),
            "arm": r.get("arm", ""),
            "arm_label": RESEARCH_ARMS.get(str(r.get("arm", "")), {}).get("label", r.get("arm", "")),
            "oos_cagr_pct": r.get("oos_cagr_pct", 0.0),
            "oos_mdd_pct": r.get("oos_mdd_pct", 0.0),
            "oos_calmar": r.get("oos_calmar", 0.0),
            "oos_calmar_delta": r.get("oos_calmar_delta", 0.0),
            "deflated_hurdle": r.get("deflated_hurdle", 0.02),
            "genome_hash": r.get("genome_hash", ""),
        }
        for r in memory_rows
        if r.get("verdict") == "PROMOTED"
    ][::-1]

    return {
        "total_rounds": total_rounds,
        "total_promotions": total_promotions,
        "unique_genomes_tested": unique_hashes,
        "arm_leaderboard": leaderboard,
        "per_asset_status": hurdle_by_asset,
        "promotions_log": promotions_log[:30],
        "recent_rounds": recent,
    }
