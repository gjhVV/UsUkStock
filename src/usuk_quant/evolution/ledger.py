"""Append-only JSONL Live Signal Ledger & AI Evolution Audit Log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from usuk_quant.config import DATA_DIR

SIGNAL_LEDGER_PATH = DATA_DIR / "signal_ledger.jsonl"
EVOLUTION_HISTORY_PATH = DATA_DIR / "evolution_history.jsonl"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Never truncate a damaged audit trail during a rerun.
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def record_daily_signals(
    signals: List[Dict[str, Any]],
    path: Path = SIGNAL_LEDGER_PATH,
    max_rows: int = 2000,
) -> List[Dict[str, Any]]:
    """Freeze the first declaration for each asset and trading date."""
    by_id = {}
    for sig in _read_jsonl(path) + signals:
        by_id.setdefault((sig["date"], sig["asset_key"]), sig)

    merged = sorted(by_id.values(), key=lambda r: (str(r.get("date", "")), str(r.get("asset_key", ""))))
    if len(merged) > max_rows:
        merged = merged[-max_rows:]
    _write_jsonl(path, merged)
    return merged


def record_evolution_run(
    summary: Dict[str, Any],
    path: Path = EVOLUTION_HISTORY_PATH,
    max_rows: int = 365,
) -> List[Dict[str, Any]]:
    """Append an AI evolution audit record (one per run/day)."""
    existing = _read_jsonl(path)
    entry = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        **summary,
    }
    # Deduplicate same market_date + mode so reruns stay clean
    key = (entry.get("market_date"), entry.get("mode"))
    filtered = [r for r in existing if (r.get("market_date"), r.get("mode")) != key]
    filtered.append(entry)
    if len(filtered) > max_rows:
        filtered = filtered[-max_rows:]
    _write_jsonl(path, filtered)
    return filtered
