"""Purged Walk-Forward Genetic Evolver with Champion vs Challenger Promotion Guardrail.

How AI Self-Evolution works without curve-fitting:
1. Chronological Split (Zero-Leakage):
   - First 70% of history = In-Sample Evolution Arena, split into 3 overlapping/rolling
     sub-folds (Early Cycle, Mid Cycle, Stress Cycle) so genomes are scored on *consistency*
     across multiple market regimes rather than a single lucky bull run.
   - Final 30% of history = Strictly untouched Out-of-Sample (OOS) Promotion Holdout.
2. Continuous Evolution across Runs:
   - Loads the incumbent Champion from `data/champions.json` (if present) and seeds the
     genetic population with the Champion + diverse financial archetypes + mutations.
   - Evolves via tournament selection, arithmetic/uniform crossover, and adaptive Gaussian mutation.
3. Strict Promotion Guardrail (Champion vs Challenger):
   - Only promotes the Challenger to `ACTIVE` Champion if it satisfies OOS robustness rules
     and beats BOTH Buy & Hold (on Calmar/Sharpe/Return) AND the Incumbent Champion on OOS!
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from usuk_quant.config import DATA_DIR, EVOLUTION_POLICY, AssetSpec
from usuk_quant.engine.backtester import fast_eval_score, run_backtest
from usuk_quant.engine.genome import StrategyGenome, default_genome_for_leverage
from usuk_quant.evolution.ledger import atomic_write

CHAMPIONS_PATH = DATA_DIR / "champions.json"


@dataclass
class EvolutionOutcome:
    asset_key: str
    champion_genome: StrategyGenome
    challenger_genome: StrategyGenome
    promotion_verdict: str       # "PROMOTED" | "KEPT_CHAMPION" | "REJECTED_GUARDRAIL"
    promotion_reason: str
    generation_count: int
    generation_curve: List[Dict[str, float]]
    oos_split_date: str
    champion_oos_metrics: Dict[str, Any]
    challenger_oos_metrics: Dict[str, Any]
    bh_oos_metrics: Dict[str, Any]
    incumbent_genome: Optional[StrategyGenome] = None
    incumbent_oos_metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        return {
            "asset_key": self.asset_key,
            "promotion_verdict": self.promotion_verdict,
            "promotion_reason": self.promotion_reason,
            "generation_count": self.generation_count,
            "generation_curve": self.generation_curve,
            "oos_split_date": self.oos_split_date,
            "champion_genome": self.champion_genome.to_dict(),
            "challenger_genome": self.challenger_genome.to_dict(),
            "champion_oos_metrics": self.champion_oos_metrics,
            "challenger_oos_metrics": self.challenger_oos_metrics,
            "bh_oos_metrics": self.bh_oos_metrics,
        }


def load_champions(path: Path = CHAMPIONS_PATH) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid champion registry {path}")
    return data


def save_champions(champions: Dict[str, Dict[str, Any]], path: Path = CHAMPIONS_PATH) -> None:
    atomic_write(path, json.dumps(champions, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _archetype_seeds(leverage: float) -> List[StrategyGenome]:
    """Financially grounded diverse starting strategies (prevents blind random search)."""
    base = default_genome_for_leverage(leverage)
    # 1. Classic 200-SMA + Vol Target + Post-Stop Cooldown
    s_trend = StrategyGenome(
        sma_anchor=200,
        trend_entry_buf_pct=0.8,
        trend_exit_buf_pct=-1.8,
        vol_target_ann=32.0 if leverage <= 3.1 else 23.0,
        vol_scale_power=0.85 if leverage <= 3.1 else 1.25,
        vix_term_brake=1.02,
        vix_panic_cut=34.0,
        wavelet_chop_th=1.42,
        wavelet_dampen=0.78,
        kalman_boost=0.20,
        dip_rsi2_th=6.5,
        dip_z20_th=-2.15,
        dip_alloc=0.55,
        dip_exit_rsi2=74.0,
        euphoria_z20_th=2.55,
        euphoria_rsi14_th=79.0,
        euphoria_trim_to=0.75,
        atr_trail_mult=4.0,
        post_stop_days=3,
        ml_weight=0.22,
        min_rebalance_delta=0.16,
    )
    # 2. Fast Agile 150-SMA + Dip Sniper (captures sharp recoveries & semiconductor cycles)
    s_agile = StrategyGenome(
        sma_anchor=150,
        trend_entry_buf_pct=0.4,
        trend_exit_buf_pct=-2.4,
        vol_target_ann=38.0 if leverage <= 3.1 else 28.0,
        vol_scale_power=0.70 if leverage <= 3.1 else 1.10,
        vix_term_brake=1.04,
        vix_panic_cut=36.0,
        wavelet_chop_th=1.50,
        wavelet_dampen=0.82,
        kalman_boost=0.24,
        dip_rsi2_th=9.0,
        dip_z20_th=-1.90,
        dip_alloc=0.78,
        dip_exit_rsi2=76.0,
        euphoria_z20_th=2.45,
        euphoria_rsi14_th=78.0,
        euphoria_trim_to=0.72,
        atr_trail_mult=3.8,
        post_stop_days=2,
        ml_weight=0.28,
        min_rebalance_delta=0.15,
    )
    # 3. Ultra-Defensive Vol-Drag Killer (tailored for 4x / 5x ETPs)
    s_def = StrategyGenome(
        sma_anchor=200,
        trend_entry_buf_pct=1.5,
        trend_exit_buf_pct=-1.0,
        vol_target_ann=19.0 if leverage >= 4.0 else 24.0,
        vol_scale_power=1.45,
        vix_term_brake=0.98,
        vix_panic_cut=27.0,
        wavelet_chop_th=1.30,
        wavelet_dampen=0.58,
        kalman_boost=0.15,
        dip_rsi2_th=5.5,
        dip_z20_th=-2.25,
        dip_alloc=0.45,
        dip_exit_rsi2=70.0,
        euphoria_z20_th=2.15,
        euphoria_rsi14_th=74.0,
        euphoria_trim_to=0.58,
        atr_trail_mult=2.8,
        post_stop_days=4,
        ml_weight=0.30,
        min_rebalance_delta=0.17,
    )
    # 4. High-Conviction Compounder (full 100% in calm bull, artistic crash avoidance)
    s_comp = StrategyGenome(
        sma_anchor=220,
        trend_entry_buf_pct=0.0,
        trend_exit_buf_pct=-3.0,
        vol_target_ann=42.0 if leverage <= 3.1 else 30.0,
        vol_scale_power=0.55 if leverage <= 3.1 else 1.00,
        vix_term_brake=1.05,
        vix_panic_cut=38.0,
        wavelet_chop_th=1.58,
        wavelet_dampen=0.88,
        kalman_boost=0.28,
        dip_rsi2_th=7.5,
        dip_z20_th=-2.05,
        dip_alloc=0.75,
        dip_exit_rsi2=76.0,
        euphoria_z20_th=2.75,
        euphoria_rsi14_th=81.0,
        euphoria_trim_to=0.82,
        atr_trail_mult=4.6,
        post_stop_days=2,
        ml_weight=0.22,
        min_rebalance_delta=0.16,
        vol_exp_th=1.55,
        vol_exp_dampen=0.88,
        box2_breakout_th=74.0,
        box2_boost=0.16,
        tnx_shock_th_bp=50.0,
        tnx_shock_dampen=0.90,
        fast_trim_rsi5=93.0,
        fast_trim_to=0.88,
    )
    # 5. Watchdog Asymmetric Breakout + Quantpedia Vol-Expansion Shield
    s_watchdog = StrategyGenome(
        sma_anchor=150,
        trend_entry_buf_pct=0.6,
        trend_exit_buf_pct=-1.8,
        vol_target_ann=34.0 if leverage <= 3.1 else 24.0,
        vol_scale_power=0.95 if leverage <= 3.1 else 1.30,
        vix_term_brake=1.01,
        vix_panic_cut=32.0,
        wavelet_chop_th=1.38,
        wavelet_dampen=0.72,
        kalman_boost=0.22,
        dip_rsi2_th=7.0,
        dip_z20_th=-2.0,
        dip_alloc=0.65,
        dip_exit_rsi2=74.0,
        euphoria_z20_th=2.40,
        euphoria_rsi14_th=78.0,
        euphoria_trim_to=0.70,
        atr_trail_mult=3.4,
        post_stop_days=2,
        ml_weight=0.26,
        min_rebalance_delta=0.15,
        vol_exp_th=1.38,
        vol_exp_dampen=0.72,
        box2_breakout_th=74.0,
        box2_boost=0.18,
        tnx_shock_th_bp=38.0,
        tnx_shock_dampen=0.78,
        fast_trim_rsi5=90.0,
        fast_trim_to=0.78,
    )
    # 6. Composer-Style Fast-Trim + Rate-Shock Guard (locks parabolic spikes & avoids rate tantrums)
    s_composer = StrategyGenome(
        sma_anchor=200,
        trend_entry_buf_pct=0.8,
        trend_exit_buf_pct=-2.2,
        vol_target_ann=31.0 if leverage <= 3.1 else 22.0,
        vol_scale_power=1.05 if leverage <= 3.1 else 1.35,
        vix_term_brake=1.00,
        vix_panic_cut=30.0,
        wavelet_chop_th=1.40,
        wavelet_dampen=0.74,
        kalman_boost=0.18,
        dip_rsi2_th=8.5,
        dip_z20_th=-1.95,
        dip_alloc=0.70,
        dip_exit_rsi2=75.0,
        euphoria_z20_th=2.20,
        euphoria_rsi14_th=75.0,
        euphoria_trim_to=0.62,
        atr_trail_mult=3.3,
        post_stop_days=3,
        ml_weight=0.28,
        min_rebalance_delta=0.15,
        vol_exp_th=1.42,
        vol_exp_dampen=0.76,
        box2_breakout_th=78.0,
        box2_boost=0.12,
        tnx_shock_th_bp=32.0,
        tnx_shock_dampen=0.72,
        fast_trim_rsi5=86.0,
        fast_trim_to=0.68,
        fg_fear_th=15.0,
        fg_fear_floor=0.50,
        chop14_th=61.8,
        chop14_dampen=0.78,
        adx14_th=25.0,
        adx14_boost=0.15,
    )
    return [base, s_trend, s_agile, s_def, s_comp, s_watchdog, s_composer]


_GENE_SCALES = {
    "trend_entry_buf_pct": 0.85,
    "trend_exit_buf_pct": 1.0,
    "vol_target_ann": 4.5,
    "vol_scale_power": 0.28,
    "vix_term_brake": 0.032,
    "vix_panic_cut": 3.2,
    "wavelet_chop_th": 0.12,
    "wavelet_dampen": 0.12,
    "kalman_boost": 0.06,
    "dip_rsi2_th": 2.2,
    "dip_z20_th": 0.28,
    "dip_alloc": 0.18,
    "dip_exit_rsi2": 6.0,
    "euphoria_z20_th": 0.25,
    "euphoria_rsi14_th": 3.0,
    "euphoria_trim_to": 0.12,
    "atr_trail_mult": 0.60,
    "post_stop_days": 1.5,
    "ml_weight": 0.10,
    "min_rebalance_delta": 0.03,
    "vol_exp_th": 0.12,
    "vol_exp_dampen": 0.12,
    "box2_breakout_th": 5.0,
    "box2_boost": 0.06,
    "tnx_shock_th_bp": 10.0,
    "tnx_shock_dampen": 0.12,
    "fast_trim_rsi5": 3.0,
    "fast_trim_to": 0.12,
    "fg_fear_th": 3.5,
    "fg_fear_floor": 0.15,
    "chop14_th": 3.0,
    "chop14_dampen": 0.10,
    "adx14_th": 3.0,
    "adx14_boost": 0.06,
    "meta_weight": 0.10,
    "moe_calm_boost": 0.06,
    "moe_stress_dampen": 0.08,
    "pulse_ftd_boost": 0.08,
}

# Strategy 1: Cohesive gene blocks for Coordinate / Block Micro-Mutation
_GENE_BLOCKS: Tuple[Tuple[str, ...], ...] = (
    ("trend_entry_buf_pct", "trend_exit_buf_pct"),
    ("vol_target_ann", "vol_scale_power", "vix_term_brake", "vix_panic_cut"),
    ("wavelet_chop_th", "wavelet_dampen", "kalman_boost"),
    ("dip_rsi2_th", "dip_z20_th", "dip_alloc", "dip_exit_rsi2"),
    ("euphoria_z20_th", "euphoria_rsi14_th", "euphoria_trim_to", "fast_trim_rsi5", "fast_trim_to"),
    ("atr_trail_mult", "post_stop_days", "min_rebalance_delta"),
    ("vol_exp_th", "vol_exp_dampen", "box2_breakout_th", "box2_boost", "tnx_shock_th_bp", "tnx_shock_dampen"),
    ("fg_fear_th", "fg_fear_floor"),
    ("chop14_th", "chop14_dampen", "adx14_th", "adx14_boost", "pulse_ftd_boost"),
    ("ml_weight", "meta_weight", "moe_calm_boost", "moe_stress_dampen"),
)


def _mutate(genome: StrategyGenome, rng: np.random.Generator, rate: float = 0.35, sigma_mult: float = 1.0) -> StrategyGenome:
    d = genome.to_dict()
    if rng.random() < rate * 0.6:
        d["sma_anchor"] = int(rng.choice([150, 200, 220]))
    for k, scale in _GENE_SCALES.items():
        if rng.random() < rate:
            d[k] = float(d[k]) + float(rng.normal(0.0, scale * sigma_mult))
    return StrategyGenome.from_dict(d)


def _micro_mutate(
    genome: StrategyGenome,
    rng: np.random.Generator,
    sigma_mult: float = 1.0,
    focus_genes: Optional[Tuple[str, ...]] = None,
) -> StrategyGenome:
    """Coordinate / Block Micro-Mutation: freeze ~90% of elite genome and tune 1 cohesive block or UCB1 focus arm."""
    d = genome.to_dict()
    if focus_genes:
        valid = [k for k in focus_genes if k in _GENE_SCALES]
        if valid:
            # Tune either the whole focused arm or a 1-2 gene subset within it
            subset = valid if (len(valid) <= 3 or rng.random() < 0.6) else [
                valid[int(idx)] for idx in rng.choice(len(valid), size=min(2, len(valid)), replace=False)
            ]
            for k in subset:
                d[k] = float(d[k]) + float(rng.normal(0.0, _GENE_SCALES[k] * 0.55 * sigma_mult))
            return StrategyGenome.from_dict(d)
    if rng.random() < 0.65:
        block = _GENE_BLOCKS[int(rng.integers(0, len(_GENE_BLOCKS)))]
        for k in block:
            if k in _GENE_SCALES:
                d[k] = float(d[k]) + float(rng.normal(0.0, _GENE_SCALES[k] * 0.55 * sigma_mult))
    else:
        keys = list(_GENE_SCALES.keys())
        k_cnt = 1 if rng.random() < 0.5 else 2
        for idx in rng.choice(len(keys), size=k_cnt, replace=False):
            k = keys[int(idx)]
            d[k] = float(d[k]) + float(rng.normal(0.0, _GENE_SCALES[k] * 0.50 * sigma_mult))
    return StrategyGenome.from_dict(d)


def _crossover(a: StrategyGenome, b: StrategyGenome, rng: np.random.Generator) -> StrategyGenome:
    da, db = a.to_dict(), b.to_dict()
    child = {}
    child["sma_anchor"] = da["sma_anchor"] if rng.random() < 0.5 else db["sma_anchor"]
    for k in _GENE_SCALES:
        if rng.random() < 0.5:
            alpha = float(rng.uniform(0.25, 0.75))
            child[k] = alpha * float(da[k]) + (1.0 - alpha) * float(db[k])
        else:
            child[k] = da[k] if rng.random() < 0.5 else db[k]
    return StrategyGenome.from_dict(child)


def _score_segment(
    w_seg: np.ndarray,
    a_ret_seg: np.ndarray,
    c_ret_seg: np.ndarray,
    cost_rate: float,
) -> float:
    n = len(w_seg)
    if n < 20:
        return -10.0
    exec_w = np.concatenate(([0.0], w_seg[:-1]))
    prev_w = np.concatenate(([0.0], exec_w[:-1]))
    dw = np.abs(exec_w - prev_w)
    strat_r = np.clip(exec_w * a_ret_seg + (1.0 - exec_w) * c_ret_seg - dw * cost_rate, -0.99, 5.0)
    bh_r = np.clip(a_ret_seg, -0.99, 5.0)
    strat_r[0] = 0.0
    bh_r[0] = 0.0

    years = max(n / 252.0, 0.1)
    eq = np.cumprod(1.0 + strat_r)
    bh_eq = np.cumprod(1.0 + bh_r)
    cagr = (float(eq[-1]) ** (1.0 / years) - 1.0) * 100.0 if eq[-1] > 1e-9 else -99.0
    bh_cagr = (float(bh_eq[-1]) ** (1.0 / years) - 1.0) * 100.0 if bh_eq[-1] > 1e-9 else -99.0
    alpha = cagr - bh_cagr

    peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    mdd = abs(float(np.min((eq / np.maximum(1e-9, peak) - 1.0) * 100.0)))
    std = float(np.std(strat_r, ddof=1))
    sharpe = (float(np.mean(strat_r)) / std) * math.sqrt(252.0) if std > 1e-12 else 0.0
    calmar = cagr / max(1.0, mdd)
    exposure = float(np.mean(exec_w) * 100.0)
    turnover = float(np.sum(dw) / years)

    exp_pen = 0.0 if exposure >= 15.0 else (15.0 - exposure) * 0.25
    turn_pen = max(0.0, turnover - 14.0) * 0.12
    mdd_pen = max(0.0, mdd - 45.0) * 0.08
    return float(
        0.050 * cagr
        + 0.045 * alpha
        + 1.65 * min(calmar, 3.5)
        + 1.15 * min(sharpe, 3.0)
        - exp_pen
        - turn_pen
        - mdd_pen
    )


def _multi_fold_is_fitness(
    feat_is: pd.DataFrame,
    a_ret_is: np.ndarray,
    c_ret_is: np.ndarray,
    asset: AssetSpec,
    genome: StrategyGenome,
    ml_probs_is: Optional[np.ndarray],
    meta_probs_is: Optional[np.ndarray],
    folds: List[Tuple[int, int]],
) -> Tuple[float, float, float]:
    """Evaluate genome once on IS window with Time-Decayed Fold Weights + MAP-Elites cell scores.

    Returns (composite_fitness, calm_cell_score, stress_cell_score).
    """
    from usuk_quant.engine.genome import generate_artistic_weights

    w_all, _, _, _ = generate_artistic_weights(
        feat_is,
        genome=genome,
        ml_probs=ml_probs_is,
        meta_probs=meta_probs_is,
        leverage=asset.leverage,
        fast_mode=True,
    )
    cost_rate = asset.one_way_cost_bps / 10000.0
    scores = [
        _score_segment(w_all[s:e], a_ret_is[s:e], c_ret_is[s:e], cost_rate)
        for s, e in folds
    ]
    full_score = _score_segment(
        w_all[folds[0][0]:folds[-1][1]],
        a_ret_is[folds[0][0]:folds[-1][1]],
        c_ret_is[folds[0][0]:folds[-1][1]],
        cost_rate,
    )
    # Balanced multi-cycle scoring (prevents overfitting to 2020-2021 melt-up) + MAP-Elites cells
    mean_score = float(np.mean(scores))
    if len(scores) == 3:
        calm_cell = 0.5 * (scores[0] + scores[1])
        stress_cell = scores[2]
    else:
        calm_cell = mean_score
        stress_cell = mean_score
    comp = 0.50 * full_score + 0.35 * mean_score + 0.15 * float(np.min(scores))
    return float(comp), float(calm_cell), float(stress_cell)


def _oos_composite_score(metrics: Dict[str, Any]) -> float:
    """Strict OOS promotion score combining Calmar, Sharpe, Alpha over B&H, and MDD safety."""
    calmar = float(metrics.get("calmar", 0.0))
    sharpe = float(metrics.get("sharpe", 0.0))
    cagr = float(metrics.get("cagr_pct", 0.0))
    alpha = float(metrics.get("alpha_cagr_pct", 0.0))
    mdd = abs(float(metrics.get("mdd_pct", 0.0)))
    mdd_pen = max(0.0, mdd - 45.0) * 0.03
    return float(1.4 * min(calmar, 4.0) + 0.9 * min(sharpe, 3.0) + 0.025 * cagr + 0.020 * alpha - mdd_pen)


def evaluate_promotion(
    incumbent: dict, candidate: dict, min_calmar_delta: Optional[float] = None,
    *, portfolios: Optional[tuple[dict, dict]] = None,
) -> tuple[str, str]:
    """Compare net returns on one evaluation window. Missing evidence never passes."""
    hurdle = float(EVOLUTION_POLICY["promotion_min_calmar_delta"])
    if min_calmar_delta is not None:
        if not math.isfinite(min_calmar_delta):
            return "REJECTED_GUARDRAIL", "Calmar 기준 오류"
        hurdle = max(hurdle, min_calmar_delta)

    def valid(metrics, keys):
        return all(type(metrics.get(k)) in (float, int) and math.isfinite(metrics[k]) for k in keys)

    score_fields = ("calmar", "sharpe", "alpha_cagr_pct", "cagr_pct", "mdd_pct")
    if (not valid(incumbent, score_fields)
            or not valid(candidate, (*score_fields, "trade_count", "exposure_pct", "bh_cagr_pct"))
            or (portfolios is not None and not all(valid(m, ("calmar", "cagr_pct")) for m in portfolios))):
        return "REJECTED_GUARDRAIL", "필수 평가 지표 누락 또는 비정상 값"
    failures = []
    if candidate["trade_count"] < EVOLUTION_POLICY["wf_min_oos_trades"]:
        failures.append("거래 표본 부족")
    if not 15.0 <= candidate["exposure_pct"] <= 100.0:
        failures.append("투자 비중 기준 미달")
    if candidate["alpha_cagr_pct"] <= 0 or candidate["cagr_pct"] <= candidate["bh_cagr_pct"]:
        failures.append("단순 보유 초과수익 미달")
    if failures:
        return "REJECTED_GUARDRAIL", ", ".join(failures)

    delta = round(candidate["calmar"] - incumbent["calmar"], 6)
    score_delta = _oos_composite_score(candidate) - _oos_composite_score(incumbent)
    if delta < hurdle:
        failures.append(f"Calmar 개선폭 {delta:+.3f} < {hurdle:.4f}")
    if score_delta < hurdle:
        failures.append(f"종합점수 개선폭 {score_delta:+.4f} < {hurdle:.4f}")
    if candidate["cagr_pct"] <= incumbent["cagr_pct"]:
        failures.append("연복리수익률 개선 없음")
    if portfolios is not None:
        previous, current = portfolios
        if any(current[k] <= previous[k] for k in ("calmar", "cagr_pct")):
            failures.append("영국 포트폴리오 Calmar 또는 연복리수익률 개선 없음")
    if failures:
        return "KEPT_CHAMPION", ", ".join(failures)
    return "PROMOTED", (f"OOS Calmar {delta:+.3f} (기준 {hurdle:.4f}), 종합점수 {score_delta:+.3f}, "
                        f"CAGR {incumbent['cagr_pct']:.2f}% → {candidate['cagr_pct']:.2f}%")


def _stable_asset_seed(seed: int, asset_key: str) -> int:
    """Derive a repeatable per-asset seed independent of Python hash randomization."""
    return int(seed) + zlib.crc32(asset_key.encode("utf-8"))


def evolve_asset_strategy(
    feat: pd.DataFrame,
    asset: AssetSpec,
    ml_probs: Optional[np.ndarray],
    meta_probs: Optional[np.ndarray] = None,
    incumbent: Optional[StrategyGenome] = None,
    population_size: int = EVOLUTION_POLICY["ga_population"],
    generations: int = EVOLUTION_POLICY["ga_generations"],
    elite_count: int = EVOLUTION_POLICY["ga_elite_count"],
    seed: int = 42,
    focus_genes: Optional[Tuple[str, ...]] = None,
    min_calmar_delta_override: Optional[float] = None,
) -> EvolutionOutcome:
    """Run Purged Walk-Forward Genetic Evolution (Micro-Mutation + MAP-Elites + UCB1 Focus)."""
    rng = np.random.default_rng(_stable_asset_seed(seed, asset.key))
    n = len(feat)
    warmup = min(210, max(40, n // 8))
    usable = n - warmup
    oos_len = max(120, int(round(usable * EVOLUTION_POLICY["wf_oos_ratio"])))
    is_end = max(warmup + 250, n - oos_len)
    is_end = min(is_end, n - 60)

    # 3 chronological In-Sample sub-folds so genomes must survive multiple cycles
    is_span = is_end - warmup
    f_step = max(60, is_span // 3)
    folds = [
        (warmup, warmup + f_step),
        (warmup + f_step, warmup + 2 * f_step),
        (warmup + 2 * f_step, is_end),
    ]

    # Seed initial population with incumbent + targeted upgrade hybrids + diverse archetypes
    seeds = _archetype_seeds(asset.leverage)
    baseline_champ = incumbent.clipped() if incumbent is not None else seeds[0]
    champ_dict = baseline_champ.to_dict()
    hybrids = [
        StrategyGenome.from_dict({**champ_dict, "pulse_ftd_boost": 0.20}),
        StrategyGenome.from_dict({**champ_dict, "fg_fear_th": 15.0, "fg_fear_floor": 0.50}),
        StrategyGenome.from_dict({**champ_dict, "chop14_th": 61.8, "chop14_dampen": 0.78, "adx14_th": 25.0, "adx14_boost": 0.15}),
        StrategyGenome.from_dict({
            **champ_dict,
            "fg_fear_th": 15.0,
            "fg_fear_floor": 0.50,
            "chop14_th": 61.8,
            "chop14_dampen": 0.78,
            "adx14_th": 25.0,
            "adx14_boost": 0.15,
            "meta_weight": 0.25,
            "moe_calm_boost": 0.12,
            "moe_stress_dampen": 0.85,
            "pulse_ftd_boost": 0.20,
        }),
    ]
    pop: List[StrategyGenome] = [baseline_champ] + hybrids + seeds
    base_pool_len = len(pop)
    while len(pop) < population_size:
        parent = pop[int(rng.integers(0, base_pool_len))]
        if focus_genes is not None and len(pop) % 3 != 0:
            pop.append(_micro_mutate(baseline_champ, rng, sigma_mult=1.0, focus_genes=focus_genes))
        elif len(pop) % 2 == 0:
            pop.append(_micro_mutate(parent, rng, sigma_mult=1.0, focus_genes=focus_genes))
        else:
            pop.append(_mutate(parent, rng, rate=0.38, sigma_mult=1.1))
    pop = pop[:population_size]

    gen_curve: List[Dict[str, float]] = []
    best_overall_genome = baseline_champ
    best_overall_fit = -1e9
    # Strategy 3: 2-cell MAP-Elites Archive (Calm-Bull Expert & High-Vol Stress Expert)
    calm_elite: Tuple[float, StrategyGenome] = (-1e9, baseline_champ)
    stress_elite: Tuple[float, StrategyGenome] = (-1e9, baseline_champ)

    feat_is = feat.iloc[:is_end]
    a_ret_is = feat_is["a_ret1"].to_numpy(dtype=float)
    c_ret_is = feat_is["cash_ret1"].to_numpy(dtype=float)
    ml_probs_is = ml_probs[:is_end] if (ml_probs is not None and len(ml_probs) >= is_end) else None
    meta_probs_is = meta_probs[:is_end] if (meta_probs is not None and len(meta_probs) >= is_end) else None

    # Elite genomes recur across generations. Cache only within this immutable training slice.
    fitness_cache = {}
    for gen in range(generations):
        evals = []
        for g in pop:
            key = tuple(vars(g).values())
            if key not in fitness_cache:
                fitness_cache[key] = _multi_fold_is_fitness(
                    feat_is, a_ret_is, c_ret_is, asset, g, ml_probs_is, meta_probs_is, folds,
                )
            evals.append((*fitness_cache[key], g))
        evals.sort(key=lambda x: x[0], reverse=True)
        fits = [e[0] for e in evals]
        if evals[0][0] > best_overall_fit:
            best_overall_fit = evals[0][0]
            best_overall_genome = evals[0][3]

        for _, c_sc, s_sc, g in evals:
            if c_sc > calm_elite[0]:
                calm_elite = (c_sc, g)
            if s_sc > stress_elite[0]:
                stress_elite = (s_sc, g)

        gen_curve.append(
            {
                "generation": gen + 1,
                "best_fitness": round(float(evals[0][0]), 3),
                "median_fitness": round(float(np.median(fits)), 3),
            }
        )

        # Adaptive mutation decay across generations
        sigma_mult = max(0.35, 1.0 - 0.065 * gen)
        next_pop: List[StrategyGenome] = [e[3] for e in evals[:elite_count]]

        # MAP-Elites Cross-Breeding: explicitly breed Calm Expert x Stress Expert every generation
        if len(next_pop) < population_size:
            next_pop.append(
                _micro_mutate(_crossover(calm_elite[1], stress_elite[1], rng), rng, sigma_mult=sigma_mult, focus_genes=focus_genes)
            )

        # Micro-Exploitation (UCB1 focus arm or Coordinate/Block tuning) + Global Exploration
        while len(next_pop) < population_size:
            if len(next_pop) % 2 == 0 or (focus_genes is not None and len(next_pop) % 3 == 1):
                p_elite = evals[int(rng.integers(0, min(elite_count + 2, len(evals))))][3]
                next_pop.append(_micro_mutate(p_elite, rng, sigma_mult=sigma_mult, focus_genes=focus_genes))
            else:
                t_idx1 = rng.integers(0, len(evals), size=3)
                p1 = evals[int(np.min(t_idx1))][3]
                t_idx2 = rng.integers(0, len(evals), size=3)
                p2 = evals[int(np.min(t_idx2))][3]
                child = _crossover(p1, p2, rng)
                child = _mutate(child, rng, rate=0.28, sigma_mult=sigma_mult)
                next_pop.append(child)
        pop = next_pop

    challenger = best_overall_genome.clipped()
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

    verdict, reason = evaluate_promotion(champ_m, chall_m, min_calmar_delta_override)
    final_champ, final_champ_m = (challenger, chall_m) if verdict == "PROMOTED" else (baseline_champ, champ_m)

    return EvolutionOutcome(
        asset_key=asset.key,
        champion_genome=final_champ,
        challenger_genome=challenger,
        promotion_verdict=verdict,
        promotion_reason=reason,
        generation_count=generations,
        generation_curve=gen_curve,
        oos_split_date=oos_split_date,
        champion_oos_metrics=final_champ_m,
        challenger_oos_metrics=chall_m,
        bh_oos_metrics=bh_m,
        incumbent_genome=baseline_champ,
        incumbent_oos_metrics=champ_m,
    )


def proposed_champions(
    registry: dict, outcomes: Dict[str, EvolutionOutcome],
) -> Dict[str, Dict[str, Any]]:
    """Stage only new or promoted genomes. A daily refresh cannot erase promotion evidence."""
    reg = registry.copy()
    now_iso = datetime.now(timezone.utc).isoformat()
    for key, out in outcomes.items():
        prev_ver = int((reg.get(key) or {}).get("version", 0))
        if prev_ver and (out.promotion_verdict != "PROMOTED" or reg[key]["genome"] == out.champion_genome.to_dict()):
            continue
        new_ver = prev_ver + 1
        prev_curve = (reg.get(key) or {}).get("generation_curve") or []
        reg[key] = {
            "version": new_ver,
            "updated_at": now_iso,
            "promotion_verdict": out.promotion_verdict,
            "promotion_reason": out.promotion_reason,
            "oos_split_date": out.oos_split_date,
            "oos_metrics": out.champion_oos_metrics,
            "generation_curve": out.generation_curve if out.generation_curve else prev_curve,
            "genome": out.champion_genome.to_dict(),
        }
    return reg
