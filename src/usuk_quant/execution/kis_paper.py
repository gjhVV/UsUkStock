"""KIS (한국투자증권) 해외주식 모의투자(VTS) 매매 최적화 및 실행 엔진.

설계 핵심:
1. 미국장(TQQQ->NASD, SOXL->AMEX)은 한투 모의투자(VTS) 해외주식 API로 실주문 실행,
   영국 LSE(QQQ5.L, SOXL.L, SMH3.L)는 한투 모의투자 미지원으로 로컬 SHADOW_PAPER 원장 동기화.
2. 매도 우선(SELL -> BUY) 주문 정렬로 USD 예수금 확보 후 매수 실행.
3. 최소 리밸런싱 데드밴드(min_rebalance_delta), 지정가 슬리피지 버퍼(±15bp),
   과도한 갭상승 추격매수 차단(max_gap_up_pct), 스탑로스 강제청산, 원장 기반 중복주문 방지(멱등성).
4. 기본값은 dry_run=True이며, KIS_APP_KEY 미설정 시에도 로컬 모의원장 시뮬레이션이 100% 동작.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from usuk_quant.config import DATA_DIR
from usuk_quant.scheduler.market_clock import is_market_open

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
            raise RuntimeError(f"KIS VTS token error: {data}")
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
        """모의계좌 미국주식 잔고(예수금 USD, 보유수량 dict) 조회."""
        resp = requests.get(
            f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-balance",
            headers=self._headers("VTTS3012R"),
            params={
                "CANO": self.cano,
                "ACNT_PRDT_CD": self.acnt_prdt_cd,
                "OVRS_EXCG_CD": "NASD",
                "TR_CRCY_CD": "USD",
                "CTX_AREA_FK200": "",
                "CTX_AREA_NK200": "",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        holdings: Dict[str, int] = {}
        for row in data.get("output1") or []:
            sym = str(row.get("ovrs_pdno", "")).strip()
            qty = int(float(row.get("ovrs_cblc_qty", 0) or 0))
            if sym and qty > 0:
                holdings[sym] = qty
        raw_out2 = data.get("output2")
        out2 = raw_out2[0] if isinstance(raw_out2, list) and raw_out2 else (raw_out2 if isinstance(raw_out2, dict) else {})
        cash_usd = 0.0
        for key in ("frcr_dncl_amt_2", "ovrs_ord_psbl_amt", "frcr_ord_psbl_amt1"):
            val = float(out2.get(key, 0.0) or 0.0)
            if val > 0.0:
                cash_usd = val
                break

        if cash_usd <= 0.0:
            try:
                ps_resp = requests.get(
                    f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-psamount",
                    headers=self._headers("VTTS3007R"),
                    params={
                        "CANO": self.cano,
                        "ACNT_PRDT_CD": self.acnt_prdt_cd,
                        "OVRS_EXCG_CD": "NASD",
                        "OVRS_ORD_UNPR": "50.00",
                        "ITEM_CD": "TQQQ",
                    },
                    timeout=self.timeout,
                )
                ps_json = ps_resp.json() if ps_resp.ok else {}
                ps_out = ps_json.get("output") or {}
                print(f"[KIS_VTS] VTTS3007R rt_cd={ps_json.get('rt_cd')} msg={ps_json.get('msg1')} out={ps_out}")
                for key in ("ovrs_ord_psbl_amt", "ord_psbl_frcr_amt", "frcr_ord_psbl_amt1", "max_ord_psbl_amt"):
                    val = float(ps_out.get(key, 0.0) or 0.0)
                    if val > 0.0:
                        cash_usd = val
                        break
            except Exception as exc:
                print(f"[KIS_VTS] VTTS3007R error: {exc}")

        if cash_usd <= 0.0:
            try:
                pb_resp = requests.get(
                    f"{VTS_BASE_URL}/uapi/overseas-stock/v1/trading/inquire-present-balance",
                    headers=self._headers("VTRP6504R"),
                    params={
                        "CANO": self.cano,
                        "ACNT_PRDT_CD": self.acnt_prdt_cd,
                        "WCRC_FRCR_DVSN_CD": "02",
                        "NATN_CD": "840",
                        "TR_MKET_CD": "00",
                        "INQR_DVSN_CD": "00",
                    },
                    timeout=self.timeout,
                )
                pb_json = pb_resp.json() if pb_resp.ok else {}
                pb_out2 = pb_json.get("output2") or []
                pb_out3 = pb_json.get("output3") or {}
                print(f"[KIS_VTS] VTRP6504R rt_cd={pb_json.get('rt_cd')} msg={pb_json.get('msg1')} out2={pb_out2[:1] if isinstance(pb_out2, list) else pb_out2} out3={pb_out3}")
                row2 = pb_out2[0] if isinstance(pb_out2, list) and pb_out2 else (pb_out2 if isinstance(pb_out2, dict) else {})
                for key in ("frcr_dncl_amt_2", "frcr_use_psbl_amt"):
                    val = float(row2.get(key, 0.0) or 0.0)
                    if val > 0.0:
                        cash_usd = val
                        break
                if cash_usd <= 0.0 and isinstance(pb_out3, dict):
                    val = float(pb_out3.get("frcr_use_psbl_amt", 0.0) or 0.0)
                    if val > 0.0:
                        cash_usd = val
            except Exception as exc:
                print(f"[KIS_VTS] VTRP6504R error: {exc}")

        return cash_usd, holdings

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

    # SELL 우선 실행 후 BUY 실행 (예수금 확보)
    ordered = sells + buys
    return ordered[: policy.max_daily_orders]


def _load_ledger(path: Path, initial_capital: float) -> Dict[str, Any]:
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "cash_usd": float(initial_capital),
        "holdings": {},
        "executed_keys": [],
        "history": [],
    }


def execute_paper_plan(
    snapshot_path: Path = DATA_DIR / "dashboard_snapshot.json",
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    policy: Optional[KISExecutionPolicy] = None,
    client: Optional[KISVTSClient] = None,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """스냅샷 기반 KIS VTS(미국) + SHADOW_PAPER(영국) 모의주문 실행 및 원장 기록."""
    pol = policy or KISExecutionPolicy()
    with open(snapshot_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)

    market_date = str((snapshot.get("meta") or {}).get("market_date", ""))
    ledger = _load_ledger(ledger_path, pol.initial_capital_usd)
    holdings: Dict[str, int] = {k: int(v) for k, v in (ledger.get("holdings") or {}).items()}
    cash_usd = float(ledger.get("cash_usd", pol.initial_capital_usd))
    executed_keys = set(ledger.get("executed_keys") or [])

    if not pol.dry_run and client is None:
        client = KISVTSClient(
            app_key=os.getenv("KIS_APP_KEY", ""),
            app_secret=os.getenv("KIS_APP_SECRET", ""),
            account_no=os.getenv("KIS_ACCOUNT_NO", ""),
        )

    use_live_vts = (not pol.dry_run) and (client is not None) and client.is_configured
    if use_live_vts and client is not None:
        vts_cash, vts_holdings_by_ticker = client.fetch_us_balance()
        if vts_cash <= 0.0 and not vts_holdings_by_ticker:
            raise RuntimeError(
                "KIS 모의계좌 잔고가 0달러이고 보유 주식도 없어 매매할 수 없습니다. "
                "한국투자증권 모의투자 계좌의 달러 예수금과 API 계좌번호를 확인하세요."
            )
        cash_usd = vts_cash
        for k, a in (snapshot.get("assets") or {}).items():
            if KIS_EXCHANGE_MAP.get(k, {}).get("vts_supported"):
                tkr = a["live_signal"]["ticker"]
                holdings[k] = int(vts_holdings_by_ticker.get(tkr, 0))

    us_market_open = is_market_open("XNYS", now_utc or datetime.now(timezone.utc))

    mode_tag = "VTS" if use_live_vts else "DRY"
    plan = build_rebalance_plan(snapshot, holdings, cash_usd, pol)
    results: List[Dict[str, Any]] = []

    for order in plan:
        idem_key = f"{mode_tag}:{market_date}:{order.asset_key}:{order.side}"
        if idem_key in executed_keys:
            results.append({**order.to_dict(), "status": "SKIPPED_DUPLICATE"})
            continue
        if use_live_vts and not us_market_open:
            results.append({**order.to_dict(), "status": "SKIPPED_MARKET_CLOSED"})
            continue

        if order.side == "SELL":
            qty_exec = min(order.qty, holdings.get(order.asset_key, 0))
        else:
            qty_exec = min(order.qty, int(math.floor(cash_usd / max(1e-9, order.limit_price))))
            if qty_exec <= 0:
                results.append({**order.to_dict(), "status": "SKIPPED_INSUFFICIENT_CASH"})
                continue

        status = "SIMULATED_DRY_RUN"
        broker_resp: Dict[str, Any] = {}
        if order.channel == "KIS_VTS" and use_live_vts and client is not None:
            broker_resp = client.place_us_order(
                ticker=order.ticker,
                excd=order.excd,
                side=order.side,
                qty=qty_exec,
                limit_price=order.limit_price,
            )
            accepted = str(broker_resp.get("rt_cd")) == "0"
            status = "SUBMITTED_KIS_VTS" if accepted else "REJECTED_KIS_VTS"
        elif order.channel == "SHADOW_PAPER":
            status = "FILLED_SHADOW_PAPER"

        if status == "REJECTED_KIS_VTS":
            qty_exec = 0  # 잔고도 처리 완료 표시도 그대로 두어 다음 실행에서 다시 주문한다
        else:
            executed_keys.add(idem_key)
            # 가상 잔고 업데이트 (SELL 먼저이므로 cash_usd가 먼저 증가)
            if order.side == "SELL":
                holdings[order.asset_key] = holdings.get(order.asset_key, 0) - qty_exec
                if holdings[order.asset_key] <= 0:
                    holdings.pop(order.asset_key, None)
                cash_usd += qty_exec * order.limit_price
            else:
                holdings[order.asset_key] = holdings.get(order.asset_key, 0) + qty_exec
                cash_usd -= qty_exec * order.limit_price

        entry = {
            **order.to_dict(),
            "executed_qty": qty_exec,
            "market_date": market_date,
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "broker_msg": broker_resp.get("msg1", ""),
        }
        results.append(entry)
        ledger.setdefault("history", []).append(entry)

    ledger["cash_usd"] = round(cash_usd, 2)
    ledger["holdings"] = holdings
    ledger["executed_keys"] = sorted(executed_keys)[-500:]
    ledger["history"] = ledger.get("history", [])[-300:]
    ledger["last_updated"] = datetime.now(timezone.utc).isoformat()
    ledger["mode"] = "KIS_VTS_LIVE" if use_live_vts else "DRY_RUN"

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)

    return {
        "market_date": market_date,
        "mode": ledger["mode"],
        "portfolio_mode": pol.portfolio_mode,
        "cash_usd": ledger["cash_usd"],
        "holdings": holdings,
        "orders": results,
    }
