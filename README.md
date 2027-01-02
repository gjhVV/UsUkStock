# UsUkStock AI Quant Studio

미국장(`TQQQ`, `SOXL`)과 영국 런던거래소(`QQQ5.L`, `SOXL.L 4x`, `SMH3.L 3x`) 고배율 레버리지 ETF/ETP를 대상으로 **무누수(Zero-Leakage) 데이터 분석 · 백테스트 · 예술적 매수/매도 실행 · Purged Walk-Forward AI 자가진화**를 수행하는 퀀트 시스템입니다.

[`gjhVV/stockList`](https://gjhvv.github.io/stockList)의 Watchdog 시계열 지표·Calibrated 3종 앙상블·리스크 코어와 [`gjhVV/ai-duo`](https://gjhvv.github.io/ai-duo/)의 시간순 Walk-Forward Champion vs Challenger 승격 가드레일 설계를 통합해 고배율 레버리지 ETF의 **변동성 드래그(Volatility Drag)**를 구조적으로 이기도록 설계했습니다.

---

## 대상 종목 유니버스 (5종목)

| 구분 | 티커 | 종목명 | 배율 | 기초자산 | 편도 비용 | 시차 방어 |
|---|---|---|---|---|---|---|
| 미국 (US) | `TQQQ` | ProShares UltraPro QQQ | 3x | `QQQ` | 10 bp | T+1 시가 체결 |
| 미국 (US) | `SOXL` | Direxion Daily Semiconductor Bull 3X | 3x | `SOXX` | 10 bp | T+1 시가 체결 |
| 영국 (UK LSE) | `QQQ5.L` | Leverage Shares 5x Long US Tech 100 (USD) | 5x | `QQQ` | 25 bp | 직전 미국 종가 + T+1 시가 체결 |
| 영국 (UK LSE) | `SOXL.L` | Leverage Shares 4x Long Semiconductors (USD) | 4x | `SOXX` | 25 bp | 직전 미국 종가 + T+1 시가 체결 |
| 영국 (UK LSE) | `SMH3.L` | Leverage Shares 3x Long Semiconductors (USD) | 3x | `SMH` | 25 bp | 직전 미국 종가 + T+1 시가 체결 |

> 위험 회피(Cash Defense) 구간에서는 대기 현금을 미국 초단기 국채 ETF(`BIL`)에 파킹하며, 대시보드에서 **BIL 이자 포함 수익률**과 **순수 0% 현금 수익률**을 모두 분리 검증할 수 있습니다.

---

## 핵심 아키텍처

1. **엄격한 무누수 데이터 & 시차 엔진 (`src/usuk_quant/data/`, `indicators/`)**
   - Yahoo Finance 일봉 OHLCV 수정주가 수집 + 단일 틱 오류 자동 복구.
   - 영국 LSE는 뉴욕 마감보다 4.5시간 먼저 닫히므로 실거래 구간에서 `allow_exact_matches=False`로 **직전 미국 거래일 종가**만 참조.
   - 상장 기간이 짧은 영국 ETP(`QQQ5.L`, `SOXL.L`, `SMH3.L`)는 실거래 겹침 구간으로 보정한 2010–2026 합성 확장 데이터와 **100% 실거래 상장 구간**을 분리해 이중 검증.
2. **Watchdog × Macro 퀀트 지표 (`indicators/quant_signals.py`)**
   - 적응형 1D 칼만 필터(Kalman Filter), Haar 2-Level 웨이블릿 노이즈 비율(Wavelet Regime), TTM Squeeze Momentum, 동적 ATR Box2, Connors RSI(2), 20일 Z-Score.
   - 선행 옵션 변동성 지표: `VIX` 및 `VIX / VIX3M` 기간구조(콘탱고/백워데이션), 미국 10년물 국채금리(`^TNX`) 급등 충격.
3. **예술적 매수·매도 엔진 (`engine/genome.py`, `engine/backtester.py`)**
   - **장기 추세 히스테리시스(SMA 150/200/220)**: 횡보 휩쏘를 제거하고 하락장 초입 전량 방어.
   - **변동성 드래그 타게팅 & VIX 백워데이션 브레이크**: 3x/4x/5x 복리 훼손 구간에서 비중을 연속 감속.
   - **낙폭과대 스나이퍼(Dip-Buy Sniper)**: 극단적 투매(`RSI2`·`Z-Score`·`VIX` 진정)에서 V자 반등 포착. 반도체 3종목은 비중 30% 상한(`dip_weight_cap`).
   - **과열 분할 익절(Euphoria Trim)**: 급등 과열 구간에서 부분 수익 확정 후 눌림목 재진입.
   - **Chandelier ATR 트레일링 스탑 + 단기 쿨다운 + Freqtrade StoplossGuard**: 연속 손절 방어.
4. **자가진화 AI 엔진 (`evolution/ml_predictor.py`, `evolution/genetic_evolver.py`)**
   - **Purged Walk-Forward 3종 앙상블 ML**: `RobustLR(40%) + ExtraTrees(30%) + RBF-Nystroem(30%)`이 20거래일 엠바고(Embargo)로 미래 20일 안전 복리 국면 확률 예측(Brier ≤ 0.25·AUC 가드레일 통과 시만 `ACTIVE`).
   - **고정 격자 탐색 + Champion vs Challenger 승격 가드레일**: 초기 70% 구간에서 200일선·변동성 목표·급락 매수 비중의 고정 27조합(반도체는 급락 매수 상한 때문에 18조합)만 비교하고, 최근 30% 미학습 OOS에서 단순 보유·200일선 규칙·기존 Champion을 모두 이기고 탐색의 과최적화 확률(PBO)이 20% 이하여야만 승격되어 `data/champions.json`에 기록.

---

## 로컬 실행 & 테스트

```bash
pip install -r requirements.txt
pip install -e .

# 1. 무누수·시차·백테스트·스냅샷 계약 테스트 실행
pytest -q

# 2. 고정 격자 전략 탐색·승격 심사 + 백테스트 + 대시보드 스냅샷 갱신
python scripts/run_pipeline.py --mode evolve

# 3. 일간 시그널 빠른 갱신 (기존 검증 Champion 사용)
python scripts/run_pipeline.py --mode daily --force-refresh
```

## GitHub Pages & 자동화

[한투·IBKR 모의주문 상태와 응답 유실 시 복구 절차](docs/PAPER_ORDER_RECOVERY.md)

- **GitHub Actions** ([`.github/workflows/daily_evolve.yml`](.github/workflows/daily_evolve.yml)): 매주 평일 22:30 UTC (한국시간 오전 07:30, 영국·미국 장 마감 직후) 자동 실행되어 최신 데이터 수집, 고정된 Champion의 일간 신호 발행, 테스트 검증, `data/` 스냅샷 커밋을 수행합니다. Champion 진화·승격은 수동 실행(`workflow_dispatch`)으로만 동작합니다.
- **GitHub Pages**: 저장소 `Settings → Pages → Deploy from a branch (main / root)`를 활성화하면 `index.html` 대시보드가 즉시 서비스됩니다.
