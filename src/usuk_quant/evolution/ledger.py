"""Append-only JSONL Live Signal Ledger & AI Evolution Audit Log."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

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
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fingerprint_frame(frame: pd.DataFrame) -> str:
    """Hash a feature frame's schema, index and values for experiment provenance."""
    schema = [(str(column), str(dtype)) for column, dtype in frame.dtypes.items()]
    digest = hashlib.sha256(json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    values = pd.util.hash_pandas_object(frame, index=True, categorize=True).to_numpy(dtype="uint64")
    digest.update(values.tobytes())
    return digest.hexdigest()


def fingerprint_json(value: Any) -> str:
    """Hash JSON-compatible settings or genome parameters canonically."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def source_revision(root: Path) -> Dict[str, Any]:
    """Return git revision and cleanliness when available, preserving unknown as null."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "code_working_tree_clean": None}
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", ".", ":!data/**"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout
        clean: bool | None = not bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        clean = None
    return {"commit": revision or None, "code_working_tree_clean": clean}


def record_daily_signals(
    signals: List[Dict[str, Any]],
    path: Path = SIGNAL_LEDGER_PATH,
    max_rows: int = 2000,
) -> List[Dict[str, Any]]:
    """Idempotently upsert today's live signals keyed by (date, asset_key)."""
    existing = _read_jsonl(path)
    by_id = {(r.get("date"), r.get("asset_key")): r for r in existing}
    for sig in signals:
        by_id[(sig.get("date"), sig.get("asset_key"))] = sig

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
    # Keep distinct same-day experiments; only identical fingerprints are idempotent.
    key = (entry.get("market_date"), entry.get("mode"), entry.get("experiment_fingerprint"))
    filtered = [
        r for r in existing
        if (r.get("market_date"), r.get("mode"), r.get("experiment_fingerprint")) != key
    ]
    filtered.append(entry)
    if len(filtered) > max_rows:
        filtered = filtered[-max_rows:]
    _write_jsonl(path, filtered)
    return filtered
