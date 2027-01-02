"""KIS (한국투자증권) 해외주식 모의투자(VTS) 매매 최적화 및 실행 엔진.

설계 핵심:
1. 미국장(TQQQ->NASD, SOXL->AMEX)은 한투 모의투자(VTS) 해외주식 API로 실주문 실행,
   영국 LSE(QQQ5.L, SOXL.L, SMH3.L)는 한투 모의투자 미지원으로 로컬 SHADOW_PAPER 원장 동기화.
2. 매도 체결과 주문 가능 금액을 확인한 후에만 매도대금을 매수에 사용.
3. 최소 리밸런싱 데드밴드(min_rebalance_delta), 지정가 슬리피지 버퍼(±15bp),
   과도한 갭상승 추격매수 차단(max_gap_up_pct), 스탑로스 강제청산, 원장 기반 중복주문 방지(멱등성).
4. 기본값은 dry_run=True. 명시적인 VTS 실행은 계좌 설정과 유효한 잔고가 필요.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from usuk_quant.config import DATA_DIR
from usuk_quant.execution.paper_ledger import ledger_lock, read_ledger, write_ledger
from usuk_quant.scheduler.market_clock import TZ_NEW_YORK, is_market_open

VTS_BASE_URL = "https://openapivts.koreainvestment.com:29443"
DEFAULT_LEDGER_PATH = DATA_DIR / "kis_paper_ledger.json"

# 한투 해외주식 모의투자(VTS) 전용 대상 종목 (TQQQ, SOXL만 실행)
KIS_EXCHANGE_MAP: Dict[str, Dict[str, Any]] = {
    "TQQQ": {"excd": "NASD", "quote_excd": "NAS", "vts_supported": True},
    "SOXL": {"excd": "AMEX", "quote_excd": "AMS", "vts_supported": True},
}


@dataclass(frozen=True)
class KISExecutionPolicy:
    """한투 모의투자 주문 최적화 정책 (TQQQ · SOXL 전용)."""

    portfolio_mode: str = "us_core"      # us_core (TQQQ + SOXL)
    min_rebalance_delta: float = 0.12    # 목표 비중 변화 12% 미만이면 주문 생략(비용·휩소 절감)
    min_order_usd: float = 150.0         # 최소 주문 금액($) 미만 자투리 주문 생략
    limit_buffer_bps: float = 15.0       # 지정가 체결 버퍼(매수 +15bp, 매도 -15bp)
    max_gap_up_pct: float = 6.0          # 전일 대비 급등 추격매수 차단 임계치(%)
    max_daily_orders: int = 8            # 1일 최대 주문 건수 제한
    initial_capital_usd: float = 100000.0
    dry_run: bool = True


@dataclass
class PlannedOrder:
    asset_key: str
    ticker: str
    excd: str
    channel: str          # "KIS_VTS" | "SHADOW_PAPER"
    side: str             # "SELL" | "BUY"
    qty: int
    ref_price: float
    limit_price: float
    prev_weight_pct: float
    target_weight_pct: float
    est_value_usd: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_account_no(raw: str) -> Tuple[str, str]:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    if len(digits) >= 10:
        return digits[:8], digits[8:10]
    if len(digits) == 8:
        return digits, "01"
    return "", ""


class KISVTSClient:
    """경량 한국투자증권 모의투자(VTS) 해외주식 REST 클라이언트."""

    def __init__(self, app_key: str, app_secret: str, account_no: str, timeout: int = 12) -> None:
        self.app_key = app_key.strip()
        self.app_secret = app_secret.strip()
        self.cano, self.acnt_prdt_cd = _parse_account_no(account_no)
        self.timeout = timeout
        self._token: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return bool(self.app_key and self.app_secret and self.cano)

    def _ensure_token(self) -> str:
        if self._token:
            return self._token
        resp = requests.post(
            f"{VTS_BASE_URL}/oauth2/tokenP",
            json={
                "grant_type": "client_credentials",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        tok = data.get("access_token")
        if not tok:
            raise RuntimeError("KIS VTS token error")
        self._token = str(tok)
        return self._token

    def _headers(self, tr_id: str, hashkey: Optional[str] = None) -> Dict[str, str]:
        h = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {self._ensure_token()}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
        }
        if hashkey:
            h["hashkey"] = hashkey
        return h

    def _hashkey(self, body: Dict[str, Any]) -> str:
        resp = requests.post(
            f"{VTS_BASE_URL}/uapi/hashkey",
            headers={
                "content-type": "application/json; charset=utf-8",
                "appkey": self.app_key,
                "appsecret": self.app_secret,
            },
            json=body,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json().get("HASH", ""))

    def fetch_us_balance(self) -> Tuple[float, Dict[str, int]]:
        """Read US positions without turning an error or a partial page into an empty account."""
        resp = requests.get(
            f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-balance",
            headers=self._headers("VTTS3012R"),
            params={
                "CANO": self.cano, "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "OVRS_EXCG_CD": "NASD", "TR_CRCY_CD": "USD",
                "CTX_AREA_FK200": "", "CTX_AREA_NK200": "",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if (str(data.get("rt_cd")) != "0" or not isinstance(data.get("output1"), list)
                or resp.headers.get("tr_cont") in ("M", "F")):
            raise RuntimeError("KIS 모의계좌 잔고 조회 실패 또는 불완전한 결과")
        holdings = {}
        for row in data["output1"]:
            sym = row["ovrs_pdno"].strip()
            qty = _quantity(row["ovrs_cblc_qty"])
            if sym in holdings or not sym:
                raise ValueError("KIS 보유 종목 정보 오류")
            holdings[sym] = qty
        raw = data.get("output2") or {}
        totals = raw[0] if isinstance(raw, list) else raw
        for key in ("frcr_dncl_amt_2", "ovrs_ord_psbl_amt", "frcr_ord_psbl_amt1"):
            if totals.get(key) not in (None, ""):
                return _usd(totals[key]), holdings
        return self.fetch_buying_power("TQQQ", "NASD", 50.0), holdings

    def fetch_buying_power(self, ticker: str, excd: str, limit_price: float) -> float:
        """Use USD buying power, including a real zero. Never substitute projected proceeds."""
        resp = requests.get(
            f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-psamount",
            headers=self._headers("VTTS3007R"),
            params={
                "CANO": self.cano, "ACNT_PRDT_CD": self.acnt_prdt_cd, "OVRS_EXCG_CD": excd,
                "OVRS_ORD_UNPR": f"{limit_price:.2f}", "ITEM_CD": ticker,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if str(data.get("rt_cd")) != "0":
            raise RuntimeError("KIS 주문 가능 금액 조회 실패")
        out = data["output"]
        for key in ("ovrs_ord_psbl_amt", "ord_psbl_frcr_amt", "frcr_ord_psbl_amt1"):
            if out.get(key) not in (None, ""):
                return _usd(out[key])
        raise ValueError("KIS 주문 가능 금액 미확인")

    def fetch_us_orders(self, start: str, end: str) -> list[dict]:
        """VTTS3035R requires all symbols/sides and a blank order number in VTS."""
        params = {
            "CANO": self.cano, "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "PDNO": "", "OVRS_EXCG_CD": "", "SLL_BUY_DVSN": "00", "CCLD_NCCS_DVSN": "00",
            "ORD_STRT_DT": start.replace("-", ""), "ORD_END_DT": end.replace("-", ""),
            "SORT_SQN": "DS", "ORD_DT": "", "ORD_GNO_BRNO": "", "ODNO": "",
            "CTX_AREA_FK200": "", "CTX_AREA_NK200": "",
        }
        rows = []
        for page in range(10):
            headers = self._headers("VTTS3035R")
            if page:
                headers["tr_cont"] = "N"
            resp = requests.get(
                f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-ccnl",
                headers=headers, params=dict(params), timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            if str(data.get("rt_cd")) != "0" or not isinstance(data.get("output"), list):
                raise RuntimeError("KIS 주문·체결 조회 실패")
            rows.extend(data["output"])
            if resp.headers.get("tr_cont") not in ("M", "F"):
                return rows
            params["CTX_AREA_FK200"] = data["ctx_area_fk200"]
            params["CTX_AREA_NK200"] = data["ctx_area_nk200"]
        raise RuntimeError("KIS 주문·체결 내역 미완료")

    def place_us_order(self, ticker: str, excd: str, side: str, qty: int, limit_price: float) -> Dict[str, Any]:
        """모의계좌 미국주식 지정가 매수(VTTT1002U) / 매도(VTTT1001U) 주문."""
        tr_id = "VTTT1002U" if side == "BUY" else "VTTT1001U"
        body = {
            "CANO": self.cano,
            "ACNT_PRDT_CD": self.acnt_prdt_cd,
            "OVRS_EXCG_CD": excd,
            "PDNO": ticker,
            "ORD_QTY": str(int(qty)),
            "OVRS_ORD_UNPR": f"{limit_price:.2f}",
            "ORD_SVR_DVSN_CD": "0",
            "ORD_DVSN": "00",  # 지정가
        }
        hk = self._hashkey(body)
        resp = requests.post(
            f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/order",
            headers=self._headers(tr_id, hashkey=hk),
            json=body,
            timeout=self.timeout,
            allow_redirects=False,
        )
        if not resp.ok:
            # KIS는 업무 거절도 HTTP 500 + rt_cd 본문으로 돌려줄 수 있다. 판정이 없을 때만 통신 오류로 본다.
            try:
                data = resp.json()
            except ValueError:
                data = {}
            if not data.get("rt_cd"):
                resp.raise_for_status()
            return data
        return resp.json()


def build_rebalance_plan(
    snapshot: Dict[str, Any],
    holdings_qty: Dict[str, int],
    cash_usd: float,
    policy: KISExecutionPolicy,
    live_prices: Optional[Dict[str, float]] = None,
) -> List[PlannedOrder]:
    """스냅샷 목표비중과 현재 잔고를 비교해 비용·슬리피지 최적화된 SELL-first 주문 플랜 생성."""
    assets = snapshot.get("assets") or {}
    port = (snapshot.get("portfolios") or {}).get(policy.portfolio_mode) or {}
    target_alloc_map: Dict[str, float] = port.get("latest_allocation_pct") or {}

    if target_alloc_map:
        asset_keys = [k for k in target_alloc_map if k in assets and k in KIS_EXCHANGE_MAP]
    else:
        asset_keys = [k for k in ((snapshot.get("meta") or {}).get("asset_order") or []) if k in KIS_EXCHANGE_MAP]

    # 1. 현재 총평가액 산출
    prices: Dict[str, float] = {}
    total_equity = float(cash_usd)
    for k in asset_keys:
        sig = assets[k]["live_signal"]
        px = float((live_prices or {}).get(k) or sig["close"])
        prices[k] = px
        total_equity += float(holdings_qty.get(k, 0)) * px

    if total_equity <= 0.0:
        return []

    sells: List[PlannedOrder] = []
    buys: List[PlannedOrder] = []

    for k in asset_keys:
        a = assets[k]
        sig = a["live_signal"]
        ticker = str(sig["ticker"])
        px = prices[k]
        if px <= 0.0:
            continue

        cur_qty = int(holdings_qty.get(k, 0))
        cur_w = (cur_qty * px) / total_equity
        tgt_pct = float(target_alloc_map.get(k, sig["target_weight_pct"]))
        tgt_w = max(0.0, min(1.0, tgt_pct / 100.0))

        # 스탑로스 이탈 강제 청산 체크
        stop_p = sig.get("stop_price")
        stop_breached = stop_p is not None and px <= float(stop_p) and cur_qty > 0
        if stop_breached:
            tgt_w = 0.0

        delta_w = tgt_w - cur_w
        # 전량 청산(tgt_w == 0) 또는 신규 진입(cur_qty == 0, tgt_w >= 0.12)은 데드밴드 예외
        is_full_exit = cur_qty > 0 and tgt_w <= 0.005
        is_fresh_entry = cur_qty == 0 and tgt_w >= policy.min_rebalance_delta
        if not is_full_exit and not is_fresh_entry and abs(delta_w) < policy.min_rebalance_delta:
            continue

        # 급등 갭상승 추격매수 차단 (스나이퍼 저점매수는 예외)
        day_chg = float(sig.get("day_change_pct", 0.0))
        if delta_w > 0 and day_chg >= policy.max_gap_up_pct and sig.get("action_tag") != "DIP_SNIPER_BUY":
            continue

        ex_info = KIS_EXCHANGE_MAP.get(k, {"excd": "NASD", "vts_supported": False})
        channel = "KIS_VTS" if ex_info.get("vts_supported") else "SHADOW_PAPER"
        excd = str(ex_info.get("excd", "NASD"))
        buf = policy.limit_buffer_bps / 10000.0

        target_val = total_equity * tgt_w
        cur_val = cur_qty * px
        diff_val = target_val - cur_val

        if abs(diff_val) < policy.min_order_usd and not is_full_exit:
            continue

        if diff_val < 0:
            sell_qty = cur_qty if is_full_exit else min(cur_qty, int(math.floor(abs(diff_val) / px)))
            if sell_qty <= 0:
                continue
            lim_px = round(px * (1.0 - buf), 2)
            reason = "스탑로스 이탈 강제청산" if stop_breached else f"{sig['action_badge']} ({sig['action_tag']})"
            sells.append(
                PlannedOrder(
                    asset_key=k,
                    ticker=ticker,
                    excd=excd,
                    channel=channel,
                    side="SELL",
                    qty=sell_qty,
                    ref_price=round(px, 4),
                    limit_price=lim_px,
                    prev_weight_pct=round(cur_w * 100.0, 1),
                    target_weight_pct=round(tgt_w * 100.0, 1),
                    est_value_usd=round(sell_qty * lim_px, 2),
                    reason=reason,
                )
            )
        else:
            buy_qty = int(math.floor(diff_val / (px * (1.0 + buf))))
            if buy_qty <= 0:
                continue
            lim_px = round(px * (1.0 + buf), 2)
            buys.append(
                PlannedOrder(
                    asset_key=k,
                    ticker=ticker,
                    excd=excd,
                    channel=channel,
                    side="BUY",
                    qty=buy_qty,
                    ref_price=round(px, 4),
                    limit_price=lim_px,
                    prev_weight_pct=round(cur_w * 100.0, 1),
                    target_weight_pct=round(tgt_w * 100.0, 1),
                    est_value_usd=round(buy_qty * lim_px, 2),
                    reason=f"{sig['action_badge']} ({sig['action_tag']})",
                )
            )

    # VTS 매도 접수 후 매수는 체결과 잔고가 확인되는 다음 실행까지 보류한다.
    ordered = sells + buys
    return ordered[: policy.max_daily_orders]


_OPEN = {"PENDING_KIS_VTS", "UNKNOWN_KIS_VTS", "SUBMITTED_KIS_VTS", "PARTIALLY_FILLED_KIS_VTS"}


def _usd(value: Any) -> float:
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("KIS 금액 오류")
    return amount


def _quantity(value: Any) -> int:
    qty = float(value)
    if not qty.is_integer() or qty < 0:
        raise ValueError("KIS 수량 오류")
    return int(qty)


def _load_ledger(path: Path, initial_capital: float) -> dict:
    data = read_ledger(path)
    if data is None:
        if path == DEFAULT_LEDGER_PATH:
            raise FileNotFoundError("기존 KIS 원장이 없습니다. 주문 전에 원장을 복원하세요.")
        return {"cash_usd": initial_capital, "holdings": {}, "executed_keys": [], "history": []}
    keys = data.get("executed_keys")
    if not isinstance(keys, list) or not all(isinstance(k, str) and k.count(":") in (2, 3) for k in keys):
        raise ValueError("KIS 중복 주문 방지 기록 손상")
    for entry in data["history"]:
        if entry["status"] not in _OPEN:
            continue
        if "session_date" not in entry and entry["status"] == "SUBMITTED_KIS_VTS":
            # Before order reconciliation, submitted quantity was labelled as executed.
            sent_at = datetime.fromisoformat(entry["timestamp"])
            entry["session_date"] = sent_at.astimezone(TZ_NEW_YORK).date().isoformat()
            entry["qty"] = entry["submitted_qty"] = entry["executed_qty"]
            entry["executed_qty"] = 0
        if (entry.get("side") not in ("BUY", "SELL") or entry["asset_key"] not in KIS_EXCHANGE_MAP
                or entry.get("ticker") != entry["asset_key"]
                or _quantity(entry["qty"]) <= _quantity(entry["executed_qty"])
                or _usd(entry["limit_price"]) == 0):
            raise ValueError("KIS 미확인 주문 기록 손상")
        date.fromisoformat(entry["session_date"])
    return data


def _order_ref(number: Any) -> str:
    """Keep raw broker order numbers out of the dashboard."""
    digits = str(number or "").strip().lstrip("0")
    return hashlib.sha256(digits.encode()).hexdigest() if digits.isdigit() else ""


def _reconcile(entry: dict, rows: list[dict]) -> None:
    """Replace cumulative fills, never add them. Cash and positions come from the balance API."""
    expected_dt = entry["session_date"].replace("-", "")
    expected_side = "02" if entry["side"] == "BUY" else "01"
    matches = []
    for row in rows:
        if (str(row.get("ord_dt") or "").strip() != expected_dt
                or str(row.get("pdno") or "").strip().upper() != entry["ticker"]
                or str(row.get("sll_buy_dvsn_cd") or "").strip() != expected_side):
            continue
        ref = _order_ref(row.get("odno"))
        if not ref or (entry.get("order_ref") and ref != entry["order_ref"]):
            continue
        if (_quantity(row["ft_ord_qty"]) == entry["qty"]
                and math.isclose(_usd(row["ft_ord_unpr3"]), entry["limit_price"], abs_tol=1e-4)):
            matches.append(row)
    if len(matches) != 1:
        return  # No reliable match, including after a lost response. Keep the hold.
    row = matches[0]
    filled = _quantity(row["ft_ccld_qty"])
    remaining = _quantity(row["nccs_qty"])
    if filled < entry["executed_qty"] or filled + remaining > entry["qty"]:
        raise ValueError("KIS 누적 체결량 불일치")
    status = str(row.get("prcs_stat_name") or "").strip()
    if filled == entry["qty"]:
        state = "FILLED_KIS_VTS"
    elif remaining == 0 and status in {"취소", "취소완료", "취소확인", "전량취소", "만료"}:
        state = "CANCELLED_KIS_VTS"
    elif remaining == 0 and not filled and status in {"거부", "거절", "주문거부"}:
        state = "REJECTED_KIS_VTS"
    else:
        state = "PARTIALLY_FILLED_KIS_VTS" if filled else "SUBMITTED_KIS_VTS"
    entry.update(status=state, order_ref=_order_ref(row["odno"]), submitted_qty=entry["qty"],
                 executed_qty=filled)
    if filled and row.get("ft_ccld_unpr3"):
        entry["fill_price"] = _usd(row["ft_ccld_unpr3"])


def check_vts_readonly(
    client: Optional[KISVTSClient] = None,
    lookback_days: int = 7,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Verify KIS VTS balance & order-history schema without placing orders or touching any ledger."""
    from datetime import timedelta

    if client is None:
        client = KISVTSClient(
            os.getenv("KIS_APP_KEY", ""),
            os.getenv("KIS_APP_SECRET", ""),
            os.getenv("KIS_ACCOUNT_NO", ""),
        )
    if not client.is_configured:
        raise RuntimeError("KIS 모의계좌 설정 누락")
    now = now_utc or datetime.now(timezone.utc)
    end_d = now.astimezone(TZ_NEW_YORK).date()
    start_d = end_d - timedelta(days=max(1, int(lookback_days)))
    cash, by_ticker = client.fetch_us_balance()
    rows = client.fetch_us_orders(start_d.isoformat(), end_d.isoformat())
    statuses = sorted({str(r.get("prcs_stat_name") or "").strip() for r in rows if r.get("prcs_stat_name")})
    return {
        "mode": "READONLY_CHECK",
        "start_date": start_d.isoformat(),
        "end_date": end_d.isoformat(),
        "cash_usd": round(_usd(cash), 2),
        "holdings": {k: _quantity(by_ticker.get(k, 0)) for k in KIS_EXCHANGE_MAP},
        "order_rows_checked": len(rows),
        "observed_statuses": statuses,
    }


def _submit(client: KISVTSClient, entry: dict) -> str:
    """Acknowledge the request without simulating a fill or publishing the raw response."""
    response = client.place_us_order(
        ticker=entry["ticker"], excd=entry["excd"], side=entry["side"],
        qty=entry["qty"], limit_price=entry["limit_price"],
    )
    verdict = str(response.get("rt_cd"))
    if verdict == "1":
        entry.update(status="REJECTED_KIS_VTS", submitted_qty=0)
    elif verdict == "0":
        output = response.get("output") or {}
        entry.update(status="SUBMITTED_KIS_VTS", submitted_qty=entry["qty"],
                     order_ref=_order_ref(output.get("ODNO") or output.get("odno")))
    else:
        raise RuntimeError("KIS 주문 접수 여부 미확인")
    return response.get("msg1", "")


def execute_paper_plan(
    snapshot_path: Path = DATA_DIR / "dashboard_snapshot.json",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    policy: Optional[KISExecutionPolicy] = None,
    client: Optional[KISVTSClient] = None,
    now_utc: Optional[datetime] = None,
    checkpoint: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Hold the ledger lock through the pre-submit checkpoint and the broker response."""
    pol = policy or KISExecutionPolicy()
    if pol.dry_run:
        client = None
    else:
        if client is None:
            client = KISVTSClient(os.getenv("KIS_APP_KEY", ""), os.getenv("KIS_APP_SECRET", ""),
                                  os.getenv("KIS_ACCOUNT_NO", ""))
        if not client.is_configured:
            raise RuntimeError("KIS 모의계좌 설정 누락")
    with ledger_lock(ledger_path):
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        return _execute(snapshot, ledger_path, pol, client, now_utc or datetime.now(timezone.utc), checkpoint)


def _execute(snapshot, ledger_path, pol, client, now, checkpoint):
    market_date = date.fromisoformat(snapshot["meta"]["market_date"]).isoformat()
    session = now.astimezone(TZ_NEW_YORK).date().isoformat()
    ledger = _load_ledger(ledger_path, pol.initial_capital_usd)
    history = ledger["history"]
    keys = set(ledger["executed_keys"])
    active = [h for h in history if h["status"] in _OPEN]
    for h in active:
        keys.add(f"VTS:{h['market_date']}:{h['asset_key']}:{h['side']}")
    live = client is not None
    if active and not live:
        raise RuntimeError("KIS 미확인 주문이 있어 같은 원장에서 DRY_RUN을 실행할 수 없습니다.")
    if live:
        if active:
            rows = client.fetch_us_orders(min(h["session_date"] for h in active), session)
            for entry in active:
                _reconcile(entry, rows)
        cash, by_ticker = client.fetch_us_balance()
        cash = _usd(cash)
        holdings = {key: _quantity(by_ticker.get(key, 0)) for key in KIS_EXCHANGE_MAP}
        if cash == 0 and not by_ticker:
            raise RuntimeError("KIS 모의계좌 잔고가 0달러이고 보유 주식도 없습니다.")
    else:
        cash, holdings = ledger["cash_usd"], ledger["holdings"]

    results = []
    mode_tag = "VTS" if live else "DRY"

    def save():
        # Open orders survive history rotation. Only the broker can release their reservations.
        reserved = sum((h["qty"] - h["executed_qty"]) * h["limit_price"] for h in history
                       if h["status"] in _OPEN and h["side"] == "BUY")
        ledger.update(
            cash_usd=round(cash, 2), holdings=holdings, reserved_cash_usd=round(reserved, 2),
            executed_keys=sorted(keys, key=lambda key: (key.split(":")[-3], key))[-500:],
            history=[h for h in history[:-300] if h["status"] in _OPEN] + history[-300:],
            last_updated=datetime.now(timezone.utc).isoformat(), mode="KIS_VTS_LIVE" if live else "DRY_RUN",
        )
        write_ledger(ledger_path, ledger)

    pending = [h for h in active if h["status"] in _OPEN]
    if pending:
        results = [{**h, "status": "SKIPPED_PENDING_ORDER"} for h in pending]
    else:
        available = cash
        sale_pending = False
        us_open = is_market_open("XNYS", now)
        for order in build_rebalance_plan(snapshot, holdings, cash, pol):
            key = f"{mode_tag}:{market_date}:{order.asset_key}:{order.side}"
            if key in keys or key.split(":", 1)[1] in keys:
                results.append({**order.to_dict(), "status": "SKIPPED_DUPLICATE"})
                continue
            if live and (not us_open or session <= market_date):
                results.append({**order.to_dict(), "status": "SKIPPED_MARKET_CLOSED" if not us_open else "SKIPPED_SAME_DAY"})
                continue
            qty = order.qty
            if order.side == "BUY":
                if sale_pending:
                    results.append({**order.to_dict(), "status": "SKIPPED_PENDING_SELL"})
                    continue
                if live:
                    power = client.fetch_buying_power(order.ticker, order.excd, order.limit_price)
                    available = min(available, _usd(power))
                qty = min(qty, math.floor(available / order.limit_price))
                if qty <= 0:
                    results.append({**order.to_dict(), "status": "SKIPPED_INSUFFICIENT_CASH"})
                    continue
            entry = {
                **order.to_dict(), "qty": qty, "est_value_usd": round(qty * order.limit_price, 2),
                "market_date": market_date, "session_date": session, "executed_qty": 0,
                "timestamp": now.isoformat(), "status": "PENDING_KIS_VTS",
            }
            history.append(entry)
            keys.add(key)
            if not live:
                entry.update(status="SIMULATED_DRY_RUN", executed_qty=qty)
                delta = qty if order.side == "BUY" else -qty
                holdings[order.asset_key] = holdings.get(order.asset_key, 0) + delta
                cash -= delta * order.limit_price
                available = cash
                results.append(entry)
                continue

            save()
            if checkpoint is not None:
                checkpoint()  # No successful durable checkpoint, no POST.
            try:
                message = _submit(client, entry)
            except Exception:
                entry["status"] = "UNKNOWN_KIS_VTS"
                save()
                raise
            if entry["status"] == "REJECTED_KIS_VTS":
                keys.remove(key)
            elif order.side == "BUY":
                available -= qty * order.limit_price
            else:
                sale_pending = True
            save()
            results.append({**entry, "broker_msg": message})
    save()
    return {
        "market_date": market_date, "mode": ledger["mode"], "portfolio_mode": pol.portfolio_mode,
        "cash_usd": ledger["cash_usd"], "reserved_cash_usd": ledger["reserved_cash_usd"],
        "holdings": holdings, "orders": results,
    }
