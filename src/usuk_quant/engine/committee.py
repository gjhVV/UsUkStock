"""TradingAgents-inspired Multi-Perspective Investment Committee (Bull / Bear / Risk).

Synthesizes causal technical, volatility, and macro indicators into structured,
source-cited Bull vs Bear arguments and a Risk Manager conviction verdict.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from usuk_quant.config import AssetSpec


def build_committee_brief(
    asset: AssetSpec,
    last: pd.Series,
    target_weight_pct: float,
    ai_win_prob_pct: float,
) -> Dict[str, Any]:
    """Generate compact Bull/Bear debate & Risk Manager verdict from causal row `last`."""
    d200 = float(last.get("u_dist_sma200_pct", 0.0))
    d50 = float(last.get("u_dist_sma50_pct", 0.0))
    v20 = float(last.get("u_vol20_ann", 20.0))
    vr = float(last.get("u_vol_ratio_10_60", 1.0))
    vx = float(last.get("vix_level", 18.0))
    vt = float(last.get("vix_term_ratio", 0.95))
    tx = float(last.get("tnx_chg20_bp", 0.0))
    ks = float(last.get("u_kalman_slope5_pct", 0.0))
    b2 = float(last.get("u_box2_pos_pct", 50.0))
    r2 = float(last.get("u_rsi2", 50.0))
    zv = float(last.get("u_price_z20", 0.0))

    bulls: List[str] = []
    bears: List[str] = []

    if d200 >= 0.0:
        bulls.append(f"기초자산 SMA200 상회({d200:+.1f}%)")
    else:
        bears.append(f"기초자산 SMA200 하회({d200:+.1f}%)")

    if d50 >= 0.5 and ks > 0.0:
        bulls.append(f"50일선({d50:+.1f}%)·칼만기울기({ks:+.2f}%) 상승")
    elif ks < -0.2:
        bears.append(f"칼만 단기추세 하락({ks:+.2f}%)")

    if b2 >= 75.0:
        bulls.append(f"Box2 상단 돌파({b2:.0f}%)")
    if r2 <= 10.0 and zv <= -1.8:
        bulls.append(f"단기 과매도 반등권(RSI2={r2:.1f}, Z={zv:+.1f})")
    elif zv >= 2.1:
        bears.append(f"단기 과열 구간(Z={zv:+.2f})")

    if vt < 0.98:
        bulls.append(f"VIX 콘탱고 안정({vt:.2f})")
    elif vt >= 1.00:
        bears.append(f"VIX 백워데이션 경보({vt:.2f}, VIX={vx:.1f})")

    if vr >= 1.40:
        bears.append(f"단기 변동성 팽창({vr:.2f}x, {asset.leverage:.0f}x 감가주의)")
    if tx >= 35.0:
        bears.append(f"미10년물 금리 급등({tx:+.0f}bp)")

    if ai_win_prob_pct >= 55.0:
        bulls.append(f"ML 안전확률 우세({ai_win_prob_pct:.0f}%)")
    elif ai_win_prob_pct <= 45.0:
        bears.append(f"ML 위험국면 경고({ai_win_prob_pct:.0f}%)")

    if not bulls:
        bulls.append(f"현금대기 중 변동성({v20:.0f}%) 진정 관찰")
    if not bears:
        bears.append(f"{asset.leverage:.0f}배 레버리지 일일복리 감가 상시 경계")

    # Risk Manager conviction score (0..100)
    raw_score = 50.0 + 18.0 * (target_weight_pct / 100.0) + (ai_win_prob_pct - 50.0) * 0.6
    if d200 > 0.0:
        raw_score += 8.0
    else:
        raw_score -= 10.0
    if vt >= 1.02 or vr >= 1.50:
        raw_score -= 12.0
    conviction = int(round(max(5.0, min(98.0, raw_score))))

    if target_weight_pct <= 1.0:
        stance = "CAPITAL_PRESERVATION"
        stance_kr = "🛡️ 현금 보존"
    elif target_weight_pct >= 75.0 and conviction >= 65:
        stance = "AGGRESSIVE"
        stance_kr = "🔥 공격적 비중"
    elif target_weight_pct >= 40.0:
        stance = "BALANCED"
        stance_kr = "⚖️ 균형 운용"
    else:
        stance = "DEFENSIVE"
        stance_kr = "🐢 방어적 분할"

    return {
        "stance": stance,
        "stance_kr": stance_kr,
        "conviction_score": conviction,
        "bull_case": " · ".join(bulls[:3]),
        "bear_case": " · ".join(bears[:3]),
    }
