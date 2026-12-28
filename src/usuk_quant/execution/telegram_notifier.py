"""Daily Telegram briefing formatter & notifier for UsUkStock AI Quant Studio."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

PULSE_ICON = {
    "UPTREND": "🟢 상승추세",
    "UNDER_PRESSURE": "🟡 매물압박",
    "CORRECTION": "🔴 조정국면",
}


def format_daily_telegram_brief(snapshot: Dict[str, Any]) -> str:
    """Format a compact, high-signal Korean daily briefing from dashboard_snapshot.json."""
    meta = snapshot.get("meta") or {}
    mp = meta.get("macro_pulse") or {}
    ph = meta.get("pipeline_health") or {}
    assets = snapshot.get("assets") or {}
    order = meta.get("asset_order") or list(assets.keys())

    pulse_label = mp.get("market_pulse_label", "UPTREND")
    pulse_txt = PULSE_ICON.get(pulse_label, pulse_label)
    dd_spy = mp.get("pulse_spy_dd", 0)
    dd_qqq = mp.get("pulse_qqq_dd", 0)

    lines: List[str] = [
        f"📊 <b>UsUkStock AI 데일리 브리핑 ({meta.get('market_date', '-')})</b>",
        f"• Market Pulse: <b>{pulse_txt}</b> (분산일 SPY {dd_spy} · QQQ {dd_qqq})",
        f"• 거시: VIX <b>{mp.get('vix', 0):.1f}</b> (비율 {mp.get('vix_term_ratio', 1):.2f}) | 공포탐욕 <b>{mp.get('fear_greed', 50):.0f}/100</b> | 10Y {mp.get('tnx_10y', 0):.2f}%",
        f"• AI 헬스: Primary {ph.get('active_ml_count', 0)}/5 · Meta {ph.get('meta_ml_active_count', 0)}/5 · AUC {ph.get('avg_ml_auc', 0):.3f}",
        "",
        "🎯 <b>종목별 T+1 목표 비중</b>",
    ]

    for key in order:
        a = assets.get(key) or {}
        spec = a.get("spec") or {}
        sig = a.get("live_signal") or {}
        delta = float(sig.get("delta_weight_pct", 0.0))
        d_str = f" ({delta:+.0f}%p)" if abs(delta) >= 1.0 else ""
        stop_p = sig.get("stop_price")
        stop_str = f" | 스탑 ${stop_p:.2f}" if stop_p else ""
        lines.append(
            f"• <b>{spec.get('ticker', key)}</b> ({spec.get('leverage', 3):.0f}x): "
            f"{sig.get('action_badge', '-')} <b>{sig.get('target_weight_pct', 0):.0f}%</b>{d_str} "
            f"| AI {sig.get('ai_win_prob_pct', 50):.0f}%{stop_str}"
        )

    inv = snapshot.get("inverse_lane")
    if inv:
        live_inv = inv.get("live") or {}
        sw = "🚨 ON" if live_inv.get("switch_on") else "🧊 OFF (현금대기)"
        lines.append("")
        lines.append(
            f"🛡️ <b>별도 인버스 레인 (SQQQ · {inv.get('status', 'OBSERVE')})</b>: "
            f"스위치 {sw} · 비중 <b>{live_inv.get('target_weight_pct', 0):.0f}%</b>"
        )

    ops = snapshot.get("ops_report") or {}
    top_trig = ops.get("top_trusted_trigger")
    if top_trig:
        lines.append(
            f"🏆 최고 신뢰 시그널: <code>{top_trig['tag']}</code> "
            f"(승률 {top_trig['win_rate_pct']:.0f}% · 손익비 {top_trig['payoff_ratio']:.2f})"
        )

    lines.append("")
    lines.append("🔗 https://gjhvv.github.io/UsUkStock/")
    return "\n".join(lines)


def send_telegram_brief(
    snapshot_path: Path,
    dry_run: bool = False,
    bot_token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Send daily Korean briefing via Telegram Bot API (safe dry-run if secrets unset)."""
    with open(snapshot_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)

    text = format_daily_telegram_brief(snapshot)
    token = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()

    if dry_run or not token or not cid:
        return {
            "mode": "DRY_RUN",
            "sent": False,
            "reason": "TELEGRAM_BOT_TOKEN/CHAT_ID 미설정 또는 dry-run 모드",
            "preview": text,
        }

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": cid,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return {"mode": "LIVE", "sent": bool(body.get("ok")), "response": body}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Telegram sendMessage failed ({exc.code}): {detail}") from exc
