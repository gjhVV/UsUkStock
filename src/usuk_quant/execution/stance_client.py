"""Clean-room Stance (stance/1) open protocol client for external no-backfill live verification.

Never sends account balances, orders, or broker credentials — declares ONLY target weights
for US core leveraged ETFs (TQQQ, SOXL) so an external server seals timestamp & price.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_STANCE_URL = "https://analysis.stocksimulation.kr/api/stance/v1"
STANCE_PROTOCOL = "stance/1"
US_STANCE_SYMBOLS = ("TQQQ", "SOXL")


class StanceClient:
    """Minimal stdlib HTTP client implementing the open stance/1 declaration protocol."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout = float(timeout)

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "UsUkStock-AI-Quant/1.0",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Stance API {method} {path} failed ({exc.code}): {detail}") from exc

    def get_portfolio(self) -> Dict[str, Any]:
        return self._request("GET", "/portfolio")

    def declare_set(self, seq: int, symbol: str, target_weight: float, reason: str = "") -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "protocol": STANCE_PROTOCOL,
            "seq": int(seq),
            "kind": "set",
            "symbol": str(symbol).upper(),
            "target_weight": round(float(max(0.0, min(1.0, target_weight))), 4),
        }
        if reason:
            payload["reason"] = reason[:180]
        return self._request("POST", "/stances", payload)

    def declare_hold(self, seq: int, reason: str = "no rebalance needed") -> Dict[str, Any]:
        return self._request(
            "POST",
            "/stances",
            {
                "protocol": STANCE_PROTOCOL,
                "seq": int(seq),
                "kind": "hold",
                "reason": reason[:180],
            },
        )


def extract_us_target_weights(snapshot: Dict[str, Any]) -> List[Tuple[str, float, str]]:
    """Extract normalized US portfolio target weights (sum <= 1.0) from dashboard_snapshot.json."""
    us_port = ((snapshot.get("portfolios") or {}).get("us_core") or {})
    alloc_map = us_port.get("latest_allocation_pct") or {}
    assets = snapshot.get("assets") or {}

    targets: List[Tuple[str, float, str]] = []
    if isinstance(alloc_map, dict) and any(sym in alloc_map for sym in US_STANCE_SYMBOLS):
        for ticker in US_STANCE_SYMBOLS:
            w = max(0.0, min(1.0, float(alloc_map.get(ticker, 0.0)) / 100.0))
            sig = (assets.get(ticker) or {}).get("live_signal") or {}
            reason = f"{sig.get('action_tag', 'SIGNAL')} | AI={sig.get('ai_win_prob_pct', 50)}%"
            targets.append((ticker, round(w, 4), reason))
    else:
        for ticker in US_STANCE_SYMBOLS:
            sig = (assets.get(ticker) or {}).get("live_signal") or {}
            w = max(0.0, min(1.0, float(sig.get("target_weight_pct", 0.0)) / 100.0)) * 0.5
            reason = f"{sig.get('action_tag', 'SIGNAL')} | AI={sig.get('ai_win_prob_pct', 50)}%"
            targets.append((ticker, round(w, 4), reason))

    # Guarantee total declared weight <= 1.0
    total = sum(w for _, w, _ in targets)
    if total > 1.0:
        targets = [(sym, round(w / total, 4), r) for sym, w, r in targets]
    return targets


def sync_snapshot_to_stance(
    snapshot_path: Path,
    dry_run: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Declare latest US target weights to Stance (or simulate cleanly in dry-run mode)."""
    with open(snapshot_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)

    targets = extract_us_target_weights(snapshot)
    market_date = (snapshot.get("meta") or {}).get("market_date", "")
    url = (base_url or os.environ.get("STANCE_URL") or DEFAULT_STANCE_URL).strip()
    key = (api_key if api_key is not None else os.environ.get("STANCE_API_KEY", "")).strip()

    if dry_run or not key:
        res = {
            "mode": "DRY_RUN",
            "market_date": market_date,
            "url": url,
            "reason": "STANCE_API_KEY 미설정 또는 dry-run 모드",
            "declarations": [
                {
                    "protocol": STANCE_PROTOCOL,
                    "kind": "set",
                    "symbol": sym,
                    "target_weight": w,
                    "reason": f"[{market_date}] {r}",
                }
                for sym, w, r in targets
            ],
        }
        _record_stance_ledger(snapshot_path.parent / "stance_ledger.json", res)
        return res

    client = StanceClient(url, key)
    portfolio = client.get_portfolio()
    if "last_seq" not in portfolio:
        raise RuntimeError(f"Stance /portfolio missing last_seq: {portfolio}")
    next_seq = int(portfolio["last_seq"]) + 1

    # Inspect current positions to avoid redundant declarations
    existing_weights: Dict[str, float] = {}
    for pos in portfolio.get("positions") or []:
        sym = str(pos.get("symbol", "")).upper()
        existing_weights[sym] = float(pos.get("target_weight", pos.get("weight", 0.0)))

    verdicts: List[Dict[str, Any]] = []
    sent_any = False
    for sym, w, reason in targets:
        cur_w = existing_weights.get(sym, 0.0)
        if abs(w - cur_w) < 0.01 and not (w == 0.0 and cur_w > 0.0):
            continue
        res = client.declare_set(next_seq, sym, w, reason=f"[{market_date}] {reason}")
        verdicts.append({"seq": next_seq, "symbol": sym, "target_weight": w, "verdict": res})
        next_seq += 1
        sent_any = True

    if not sent_any:
        res = client.declare_hold(next_seq, reason=f"[{market_date}] US target weights unchanged")
        verdicts.append({"seq": next_seq, "kind": "hold", "verdict": res})

    out = {
        "mode": "LIVE",
        "market_date": market_date,
        "url": url,
        "verdicts": verdicts,
    }
    _record_stance_ledger(snapshot_path.parent / "stance_ledger.json", out)
    return out


def _record_stance_ledger(ledger_path: Path, sync_result: Dict[str, Any]) -> None:
    """Persist lightweight Stance sync metadata (never stores API keys)."""
    from datetime import datetime, timezone

    prev_total = 0
    if ledger_path.exists():
        try:
            old = json.loads(ledger_path.read_text(encoding="utf-8"))
            prev_total = int(old.get("total_declarations", 0))
        except Exception:
            prev_total = 0

    added = len(sync_result.get("verdicts") or []) if sync_result.get("mode") == "LIVE" else 0
    payload = {
        "mode": sync_result.get("mode", "DRY_RUN"),
        "url": sync_result.get("url", DEFAULT_STANCE_URL),
        "last_market_date": sync_result.get("market_date", ""),
        "last_sync": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_declarations": prev_total + added,
    }
    try:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
