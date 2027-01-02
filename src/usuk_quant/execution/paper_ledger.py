"""Local paper ledger I/O. A corrupt book must never turn into a new account."""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def ledger_lock(path: Path):
    """Lock a stable sibling across read, order dispatch and atomic file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the handle also releases the lock after a crash.


def read_ledger(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise ValueError(f"원장 손상으로 주문 중단 ({path.name})") from exc
    if not isinstance(data, dict):
        raise ValueError("원장 형식 오류")
    cash = data.get("cash_usd")
    holdings = data.get("holdings")
    history = data.get("history")
    if (type(cash) not in (float, int) or not math.isfinite(cash) or cash < 0
            or not isinstance(holdings, dict)
            or any(type(q) is not int or q < 0 for q in holdings.values())
            or not isinstance(history, list)
            or any(not isinstance(h, dict) or not h.get("market_date") or not h.get("asset_key")
                   or not h.get("status") for h in history)):
        raise ValueError(f"원장 필드 오류로 주문 중단 ({path.name})")
    return data


def write_ledger(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
