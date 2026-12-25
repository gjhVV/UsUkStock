# Architecture & Quant Decision Records (`DECISIONS.md`)

> `mattpocock/skills` ADR + `deepseek-harness` `implemented/`·`rejected/` 노트 형식을 결합해,
> 미래의 에이전트(Antigravity · Codex)가 **검증된 설계 원칙**을 유지하고 **이미 실패가 입증된 함정**을 반복하지 않도록 기록합니다.

---

## Implemented (검증·적용 완료)

### 1. UK LSE 시차 무누수 정렬 (`allow_exact_matches=False`)
- **배경**: 런던거래소(`QQQ5.L`, `SOXL.L`, `SMH3.L`)는 미국 정규장 마감보다 4.5시간 먼저 마감함.
- **결정**: 실거래 바(`is_synthetic == False`)에는 당일 미국 종가가 아닌 **직전 미국 종가**만 정렬([`quant_signals.py`](../src/usuk_quant/indicators/quant_signals.py)).
- **불변식**: `test_uk_lse_timezone_lag_no_same_day_us_peek`로 기계적 검증.

### 2. Safe-Compounding ML 타겟 라벨
- **배경**: 3x~5x 레버리지 ETF의 미래 수익률 직접 예측은 노이즈가 커서 AUC `0.468` (SHADOW)로 탈락.
- **결정**: 기초자산의 향후 20거래일 **변동성 상한 + 최대낙폭 하한(안전 복리 국면)** 분류로 전환해 전 종목 AUC `0.577~0.606` (ACTIVE) 달성([`ml_predictor.py`](../src/usuk_quant/evolution/ml_predictor.py)).

### 3. 런타임 경계 불변식 검증 (`validate_snapshot_invariants`)
- **배경**: `deepseek-harness`의 런타임 경계 검증 원칙 적용. 백테스트·진화 출력이 스냅샷 계약을 깨뜨리면 대시보드 JSON 저장 전에 즉시 차단해야 함.
- **결정**: `run_full_pipeline`이 `dashboard_snapshot.json`을 디스크에 쓰기 직전 `validate_snapshot_invariants()`를 호출해 스키마·유한수·비중 범위·알파 계약을 검증([`pipeline.py`](../src/usuk_quant/pipeline.py)).

---

## Rejected (실험 후 폐기 — 재시도 금지)

### 1. 하드 패닉 실드 / 스탑 래치 (`fast_crash_shield`, `stopped_latch`)
- **실패 이유**: 3x~5x 레버리지 ETF는 급락 바닥 직후 첫 2~3일 V자 반등에서 연간 수익의 상당 부분이 발생함. 쿨다운을 넘어 재진입을 잠그는 래치는 V자 반등을 놓쳐 CAGR을 크게 훼손함.
- **대안**: 유전 진화로 최적화되는 짧은 `post_stop_days` (1~4일) 쿨다운만 유지.

### 2. 하방 반분산(Downside-Semivol) 단일 타겟 전환
- **실패 이유**: 상승장 내 단기 급락에도 변동성 타겟이 과도하게 축소되어 `TQQQ`/`SOXL` 장기 복리 수익률이 하락함.

### 3. 무조건적 상시 양방향 스위칭 (`TQQQ ↔ SQQQ` 100% 전환)
- **실패 이유**: 일일 리셋 인버스 ETF의 구조적 음의 드리프트 + 강세장 중간 급락 시 V자 반등에 양방향 휩소(체감 6배 손실) + 런던장 시차·25bp 비용 누적.
- **재도입 조건**: 3중 거시 하락 확정 조건 + 최대 30~50% 한도의 **조건부 위기 전용 헷지**만 `docs/CODEX_TASKS.md` Milestone 2로 별도 아블레이션 검증 후 검토.

### 4. 자체 무누수 공포탐욕 극단반등 부스트 (`C_FEAR_BOOST`, `HYG/IEF/TLT`)
- **배경**: CNN 원본 API는 봇 차단(418) 및 1년치 제한이 있어 `SPY/SMA125`, `VIX/SMA50(역)`, `HYG/IEF 20D`, `SPY/TLT 20D` 4종 252일 롤링 퍼센타일 복합지수(`fear_greed_score`, 0~100)를 구축.
- **결정**: 5종목 아블레이션 결과 `FG <= 15` + `RSI2 <= 15` + `VIX 고점대비 <= -1.5%` 동시 충족 시 최소 비중(`fg_fear_floor`)을 확보하는 `C_FEAR_BOOST`가 5/5 전 종목 실상장 CAGR(+0.3%p~+6.3%p) 및 OOS Calmar(`0.527 -> 0.570`)를 개선해 채택([`quant_signals.py`](../src/usuk_quant/indicators/quant_signals.py), [`genome.py`](../src/usuk_quant/engine/genome.py)).

### 4. 공포탐욕 단독 전략(`E_FG_ONLY`) & 크레딧 브레이크(`A_CREDIT_BRAKE`)
- **실패 이유**: 16년 아블레이션 결과 `E_FG_ONLY`는 CAGR `+19.6%`(vs 기존 `+44.0%`), MDD `-82.7%`로 대폭 열위. `A_CREDIT_BRAKE`(`HYG/IEF` 하락 시 0.65x 감속)는 MDD를 소폭 줄이나 OOS CAGR(`+30.4% vs +34.1%`) 및 Calmar(`0.494 vs 0.527`)를 훼손해 폐기.
