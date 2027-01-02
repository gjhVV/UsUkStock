"""Fixed-Grid Strategy Search with Champion vs Challenger Promotion Guardrail.

1. Chronological Split (Zero-Leakage):
   - First 70% of history = In-Sample search window. Final 30% = Out-of-Sample (OOS) promotion holdout.
2. Fixed grid instead of a genetic search (docs/DECISIONS.md #14):
   - Only SMA anchor, volatility target and dip-buy weight vary; every overlay stays neutral.
   - The Challenger is the grid entry with the best in-sample Sharpe. No randomness, so re-running
     on the same data cannot fish for a luckier answer.
3. Strict Promotion Guardrail (Champion vs Challenger):
   - The Challenger must beat Buy & Hold, the plain SMA200 rule (Sharpe and Calmar) AND the incumbent
     Champion on OOS, and the search must have a low Probability of Backtest Overfitting (PBO).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from usuk_quant.config import DATA_DIR, EVOLUTION_POLICY, AssetSpec
from usuk_quant.engine.backtester import next_open_returns, run_backtest, split_session_returns
from usuk_quant.engine.benchmarks import run_tqqq_benchmarks
from usuk_quant.engine.genome import StrategyGenome, default_genome_for_leverage, generate_artistic_weights

CHAMPIONS_PATH = DATA_DIR / "champions.json"


@dataclass
class EvolutionOutcome:
    asset_key: str
    champion_genome: StrategyGenome
    challenger_genome: StrategyGenome
    promotion_verdict: str       # "PROMOTED" | "KEPT_CHAMPION" | "REJECTED_GUARDRAIL"
    promotion_reason: str
    generation_curve: List[Dict[str, float]]  # Archive of the retired genetic search; empty for grid results
    oos_split_date: str
    champion_oos_metrics: Dict[str, Any]
    challenger_oos_metrics: Dict[str, Any]
    bh_oos_metrics: Dict[str, Any]
    search_pbo: Optional[float] = None      # None: not measured
    beats_sma200: Optional[bool] = None

    def to_dict(self) -> dict:
        return {
            "asset_key": self.asset_key,
            "promotion_verdict": self.promotion_verdict,
            "promotion_reason": self.promotion_reason,
            "generation_curve": self.generation_curve,
            "oos_split_date": self.oos_split_date,
            "champion_genome": self.champion_genome.to_dict(),
            "champion_oos_metrics": self.champion_oos_metrics,
            "challenger_oos_metrics": self.challenger_oos_metrics,
            "bh_oos_metrics": self.bh_oos_metrics,
            "search_pbo": self.search_pbo,
            "max_pbo": float(EVOLUTION_POLICY["promotion_max_pbo"]),
            "beats_sma200": self.beats_sma200,
        }


def load_champions(path: Path = CHAMPIONS_PATH) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_champions(champions: Dict[str, Dict[str, Any]], path: Path = CHAMPIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(champions, f, ensure_ascii=False, indent=2)


def _candidate_grid(asset: AssetSpec) -> List[StrategyGenome]:
    """SMA anchor x volatility target x dip-buy weight, all other overlays switched off."""
    base = replace(
        default_genome_for_leverage(asset.leverage),
        wavelet_dampen=1.0, kalman_boost=0.0, euphoria_trim_to=1.0, ml_weight=0.0, vol_exp_dampen=1.0,
        box2_boost=0.0, tnx_shock_dampen=1.0, fast_trim_to=1.0, fg_fear_floor=0.0, chop14_dampen=1.0,
        adx14_boost=0.0, meta_weight=0.0, moe_calm_boost=0.0, moe_stress_dampen=1.0, pulse_ftd_boost=0.0,
    )
    # Dip weights above the asset's cap trade identically; duplicates would distort the PBO ranking
    dips = sorted({min(d, asset.dip_weight_cap) for d in (0.0, 0.5, 1.0)})
    return [
        replace(base, sma_anchor=sma, vol_target_ann=base.vol_target_ann * vol, dip_alloc=dip).clipped()
        for sma, vol, dip in product((150, 200, 220), (0.7, 1.0, 1.4), dips)
    ]


def _oos_composite_score(metrics: Dict[str, Any]) -> float:
    """Strict OOS promotion score combining Calmar, Sharpe, Alpha over B&H, and MDD safety."""
    calmar = float(metrics.get("calmar", 0.0))
    sharpe = float(metrics.get("sharpe", 0.0))
    cagr = float(metrics.get("cagr_pct", 0.0))
    alpha = float(metrics.get("alpha_cagr_pct", 0.0))
    mdd = abs(float(metrics.get("mdd_pct", 0.0)))
    mdd_pen = max(0.0, mdd - 45.0) * 0.03
    return float(1.4 * min(calmar, 4.0) + 0.9 * min(sharpe, 3.0) + 0.025 * cagr + 0.020 * alpha - mdd_pen)


def _in_sample_excess_returns(
    feat_is: pd.DataFrame,
    asset: AssetSpec,
    genomes: List[StrategyGenome],
    ml_probs_is: Optional[np.ndarray],
    meta_probs_is: Optional[np.ndarray],
    warmup: int,
) -> np.ndarray:
    """Daily next-open returns over cash, one row per genome."""
    overnight, intraday = split_session_returns(
        feat_is["a_open"].to_numpy(dtype=float), feat_is["a_close"].to_numpy(dtype=float)
    )
    cash = feat_is["cash_ret1"].to_numpy(dtype=float)
    excess = []
    for g in genomes:
        w = generate_artistic_weights(
            feat_is, genome=g, ml_probs=ml_probs_is, meta_probs=meta_probs_is,
            leverage=asset.leverage, fast_mode=True, dip_cap=asset.dip_weight_cap,
        )[0]
        net, _ = next_open_returns(w, overnight, intraday, cash, asset.one_way_cost_bps / 10000.0)
        excess.append((net - cash)[warmup:])
    return np.array(excess)


def _selection_pbo(excess: np.ndarray) -> float:
    """CSCV probability that the best in-sample pick lands below the OOS median.

    Overfitting by selection needs at least two *distinct* candidate return series.
    A degenerate grid (a single candidate, or all candidates identical) offers no
    real choice and cannot be assessed, so it fails the promotion gate
    conservatively with 1.0 rather than letting purgedcv return a misleading value.
    """
    from purgedcv import probability_of_backtest_overfitting

    if len(np.unique(excess, axis=0)) < 2:
        return 1.0
    return float(probability_of_backtest_overfitting(excess, n_splits=12).pbo)


def _search_in_sample(
    feat_is: pd.DataFrame,
    asset: AssetSpec,
    genomes: List[StrategyGenome],
    ml_probs_is: Optional[np.ndarray],
    meta_probs_is: Optional[np.ndarray],
    warmup: int,
) -> Tuple[StrategyGenome, float]:
    """Best in-sample Sharpe, and the probability that such a pick lands below the median out of sample (CSCV)."""
    excess = _in_sample_excess_returns(feat_is, asset, genomes, ml_probs_is, meta_probs_is, warmup)
    sharpe = excess.mean(axis=1) / np.maximum(excess.std(axis=1, ddof=1), 1e-12)
    pbo = _selection_pbo(excess)
    return genomes[int(np.argmax(sharpe))], pbo


def evolve_asset_strategy(
    feat: pd.DataFrame,
    asset: AssetSpec,
    ml_probs: Optional[np.ndarray],
    meta_probs: Optional[np.ndarray] = None,
    incumbent: Optional[StrategyGenome] = None,
) -> EvolutionOutcome:
    """Pick the best grid strategy in-sample, then decide on OOS whether it replaces the Champion."""
    n = len(feat)
    warmup = min(210, max(40, n // 8))
    usable = n - warmup
    oos_len = max(120, int(round(usable * EVOLUTION_POLICY["wf_oos_ratio"])))
    is_end = max(warmup + 250, n - oos_len)
    is_end = min(is_end, n - 60)

    baseline_champ = (incumbent or default_genome_for_leverage(asset.leverage)).clipped()
    challenger, pbo = _search_in_sample(
        feat.iloc[:is_end],
        asset,
        _candidate_grid(asset),
        ml_probs[:is_end] if ml_probs is not None else None,
        meta_probs[:is_end] if meta_probs is not None else None,
        warmup,
    )
    oos_split_date = feat.index[is_end].strftime("%Y-%m-%d")

    # STRICT UNTOUCHED OUT-OF-SAMPLE (OOS) EVALUATION: Champion vs Challenger vs Buy & Hold
    champ_oos_res = run_backtest(feat, asset, baseline_champ, ml_probs=ml_probs, meta_probs=meta_probs, start_idx=is_end, end_idx=n)
    chall_oos_res = run_backtest(feat, asset, challenger, ml_probs=ml_probs, meta_probs=meta_probs, start_idx=is_end, end_idx=n)

    champ_m = champ_oos_res.metrics
    chall_m = chall_oos_res.metrics
    bh_m = {
        "total_return_pct": champ_m["bh_total_return_pct"],
        "cagr_pct": champ_m["bh_cagr_pct"],
        "mdd_pct": champ_m["bh_mdd_pct"],
        "sharpe": champ_m["bh_sharpe"],
        "calmar": champ_m["bh_calmar"],
    }

    champ_score = _oos_composite_score(champ_m)
    chall_score = _oos_composite_score(chall_m)
    min_delta = float(EVOLUTION_POLICY["promotion_min_calmar_delta"])
    min_trades = int(EVOLUTION_POLICY["wf_min_oos_trades"])

    # Guardrail decision
    beats_bh = (
        chall_m["calmar"] >= chall_m["bh_calmar"]
        or chall_m["cagr_pct"] > chall_m["bh_cagr_pct"]
    )
    sma_m = run_tqqq_benchmarks(feat, feat.index[is_end], asset.one_way_cost_bps / 10000.0)["sma200"]
    beats_sma200 = bool(chall_m["sharpe"] > sma_m["sharpe"] and chall_m["calmar"] > sma_m["calmar"])
    enough_trades = chall_m["trade_count"] >= min_trades and chall_m["exposure_pct"] >= 15.0
    wins_oos = chall_score >= champ_score + (min_delta if incumbent is not None else 0.0)
    max_pbo = float(EVOLUTION_POLICY["promotion_max_pbo"])

    if not enough_trades:
        verdict = "REJECTED_GUARDRAIL"
        reason = (
            f"OOS 거래 표본/노출 부족(거래 {chall_m['trade_count']}건, 노출 {chall_m['exposure_pct']}%)으로 "
            f"과적합 방지 가드레일 발동 → 기존 Champion 유지"
        )
        final_champ = baseline_champ
        final_champ_m = champ_m
    elif not beats_bh:
        verdict = "REJECTED_GUARDRAIL"
        reason = (
            f"Challenger OOS 성과(CAGR {chall_m['cagr_pct']:+.1f}%, Calmar {chall_m['calmar']:.2f})가 "
            f"단순 보유(CAGR {chall_m['bh_cagr_pct']:+.1f}%, Calmar {chall_m['bh_calmar']:.2f})를 상회하지 못해 승격 보류"
        )
        final_champ = baseline_champ
        final_champ_m = champ_m
    elif not beats_sma200:
        verdict = "REJECTED_GUARDRAIL"
        reason = (
            f"Challenger OOS(Sharpe {chall_m['sharpe']:.2f}, Calmar {chall_m['calmar']:.2f})가 단순 200일선 규칙"
            f"(Sharpe {sma_m['sharpe']:.2f}, Calmar {sma_m['calmar']:.2f})을 Sharpe와 Calmar 모두에서 이기지 못해 승격 보류"
        )
        final_champ = baseline_champ
        final_champ_m = champ_m
    elif wins_oos and not pbo <= max_pbo:
        verdict = "REJECTED_GUARDRAIL"
        reason = f"전략 탐색의 과최적화 확률(PBO) {pbo:.0%}가 한도 {max_pbo:.0%}를 넘어 승격 보류"
        final_champ = baseline_champ
        final_champ_m = champ_m
    elif wins_oos:
        verdict = "PROMOTED"
        reason = (
            f"OOS 검증 통과 및 승격(허들 +{min_delta:.3f}, PBO {pbo:.0%})! Challenger(CAGR {chall_m['cagr_pct']:+.1f}%, MDD {chall_m['mdd_pct']:.1f}%, "
            f"Calmar {chall_m['calmar']:.2f}) > 기존 Champion(CAGR {champ_m['cagr_pct']:+.1f}%, Calmar {champ_m['calmar']:.2f}) "
            f"& B&H(CAGR {chall_m['bh_cagr_pct']:+.1f}%, MDD {chall_m['bh_mdd_pct']:.1f}%)"
        )
        final_champ = challenger
        final_champ_m = chall_m
    else:
        verdict = "KEPT_CHAMPION"
        reason = (
            f"기존 Champion OOS 우세 유지(Champion 점수 {champ_score:.2f} vs Challenger {chall_score:.2f}, 허들 +{min_delta:.3f}) — "
            f"Champion CAGR {champ_m['cagr_pct']:+.1f}% vs B&H {champ_m['bh_cagr_pct']:+.1f}%"
        )
        final_champ = baseline_champ
        final_champ_m = champ_m

    return EvolutionOutcome(
        asset_key=asset.key,
        champion_genome=final_champ,
        challenger_genome=challenger,
        promotion_verdict=verdict,
        promotion_reason=reason,
        generation_curve=[],
        oos_split_date=oos_split_date,
        champion_oos_metrics=final_champ_m,
        challenger_oos_metrics=chall_m,
        bh_oos_metrics=bh_m,
        search_pbo=pbo,
        beats_sma200=beats_sma200,
    )


def update_champion_registry(
    outcomes: Dict[str, EvolutionOutcome],
    path: Path = CHAMPIONS_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Persist active Champion genomes & metadata to `data/champions.json`."""
    reg = load_champions(path)
    now_iso = datetime.now(timezone.utc).isoformat()
    for key, out in outcomes.items():
        prev_ver = int((reg.get(key) or {}).get("version", 0))
        new_ver = prev_ver + 1 if out.promotion_verdict == "PROMOTED" or prev_ver == 0 else prev_ver
        # These describe the Champion itself, so a rejected Challenger must not overwrite them
        gate = out.to_dict() if out.promotion_verdict == "PROMOTED" else (reg.get(key) or {})
        reg[key] = {
            "version": new_ver,
            "updated_at": now_iso,
            "promotion_verdict": out.promotion_verdict,
            "promotion_reason": out.promotion_reason,
            "oos_split_date": out.oos_split_date,
            "oos_metrics": out.champion_oos_metrics,
            "generation_curve": gate.get("generation_curve") or [],
            "genome": out.champion_genome.to_dict(),
            "search_pbo": gate.get("search_pbo"),
            "beats_sma200": gate.get("beats_sma200"),
        }
    save_champions(reg, path)
    return reg
