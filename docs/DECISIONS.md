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

### 4. 자체 무누수 공포탐욕 극단반등 부스트 (`C_FEAR_BOOST`, `HYG/IEF/TLT`)
- **배경**: CNN 원본 API는 봇 차단(418) 및 1년치 제한이 있어 `SPY/SMA125`, `VIX/SMA50(역)`, `HYG/IEF 20D`, `SPY/TLT 20D` 4종 252일 롤링 퍼센타일 복합지수(`fear_greed_score`, 0~100)를 구축.
- **결정**: 5종목 아블레이션 결과 `FG <= 15` + `RSI2 <= 15` + `VIX 고점대비 <= -1.5%` 동시 충족 시 최소 비중(`fg_fear_floor`)을 확보하는 `C_FEAR_BOOST`가 5/5 전 종목 실상장 CAGR(+0.3%p~+6.3%p) 및 OOS Calmar(`0.527 -> 0.570`)를 개선해 채택([`quant_signals.py`](../src/usuk_quant/indicators/quant_signals.py), [`genome.py`](../src/usuk_quant/engine/genome.py)).

### 5. 트레이딩뷰 `CHOP(14)` 횡보 감속 + `ADX(14)/DI` 추세 가속
- **배경**: 3x~5x 레버리지 ETF는 방향성 없는 박스권 횡보에서 일일 변동성 감가(Volatility Drag)가 극대화되고, 강한 추세장에서 양의 복리(Positive Compounding)가 극대화됨.
- **결정**: 5종목 아블레이션 결과 `CHOP14 >= 61.8` 횡보 감속(`×0.78`) + `ADX14 >= 25 & DI+ > DI-` 추세 가속(`+15%`) 조합이 OOS CAGR(`+35.4% -> +37.3%`), OOS Calmar(`0.549 -> 0.568`), 실상장 승률(`61.1% -> 66.5%`)을 동시 개선해 유전 진화 파라미터(`chop14_th`, `chop14_dampen`, `adx14_th`, `adx14_boost`)로 정식 통합([`quant_signals.py`](../src/usuk_quant/indicators/quant_signals.py), [`genome.py`](../src/usuk_quant/engine/genome.py)). 기존 Champion 하위호환을 위해 중립 기본값(`chop14_dampen=1.0`, `adx14_boost=0.0`) 유지.

### 6. 4대 AI 진화 아키텍처 업그레이드 (Micro-GA · 10D Stop-Survival Meta-Labeling · 2-Expert MoE/MAP-Elites · Drift-Adaptive)
- **결정**:
  1. **Coordinate/Block Micro-Mutation** ([`genetic_evolver.py`](../src/usuk_quant/evolution/genetic_evolver.py)): 기존 Champion의 ~90%를 고정하고 1~2개 응집 블록만 정밀 변이하는 50% 마이크로 탐색 트랙 도입.
  2. **10일 손절생존 Purged Walk-Forward Meta-Labeling** ([`ml_predictor.py`](../src/usuk_quant/evolution/ml_predictor.py), [`genome.py`](../src/usuk_quant/engine/genome.py)): 기존 20개 최적 ML 피처를 유지(24개 확장 시 다중공선성으로 AUC 하락 확인 후 원복)하고, 10일 엠바고 기반 단기 손절생존·변동성제어 Meta-Labeler(전 종목 OOS AUC `0.729~0.755`, 5/5 ACTIVE)로 동적 베팅 사이즈(`meta_weight`) 조절.
  3. **국면별 2-Expert MoE + MAP-Elites 아카이브** ([`genome.py`](../src/usuk_quant/engine/genome.py), [`genetic_evolver.py`](../src/usuk_quant/evolution/genetic_evolver.py)): 강세 안정 전문가(`moe_calm_boost`)와 변동성 방어 전문가(`moe_stress_dampen`)를 ML 확률로 소프트 블렌딩하고, 세대마다 `Calm Elite × Stress Elite` 교배 수행.
  4. **드리프트 감지 적응형 세대 확장** ([`pipeline.py`](../src/usuk_quant/pipeline.py)): 변동성/백워데이션/Brier 드리프트 감지 시 진화 세대를 자동 확장(`+4`세대). IS 폴드 가중치는 2020~2021 과적합 방지를 위해 균형 다중사이클(`0.50 full + 0.35 mean + 0.15 min`) 유지.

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

### 4. 공포탐욕 단독 전략(`E_FG_ONLY`) & 크레딧 브레이크(`A_CREDIT_BRAKE`)
- **실패 이유**: 16년 아블레이션 결과 `E_FG_ONLY`는 CAGR `+19.6%`(vs 기존 `+44.0%`), MDD `-82.7%`로 대폭 열위. `A_CREDIT_BRAKE`(`HYG/IEF` 하락 시 0.65x 감속)는 MDD를 소폭 줄이나 OOS CAGR(`+30.4% vs +34.1%`) 및 Calmar(`0.494 vs 0.527`)를 훼손해 폐기.

### 5. 탈락한 와치독·트레이딩뷰 지표 9종 (16년 + 30% OOS 아블레이션 기각)
기존 엔진(칼만·웨이블릿·스퀴즈·Box2·RSI2 스나이퍼) 위에 단독 오버레이 검증 결과, 9종 모두 5종목 평균 OOS Calmar(`0.549`) 및 OOS CAGR(`+35.4%`) 대비 열위로 기각:
1. **와치독 `noise(20)` 캔들 노이즈 감속**: OOS CAGR `+32.9%`, OOS Calmar `0.509` (웨이블릿과 중복, 상승장 추세 비중 과감속)
2. **와치독 `7_스토캐스틱 역추세` (`stc_slowk`)**: OOS CAGR `+30.0%`, OOS Calmar `0.454` (하락장 낙폭과대 조기 진입으로 MDD 악화)
3. **와치독 `HMA(55)` (Hull Suite) 가속**: OOS CAGR `+32.8%`, OOS Calmar `0.504` (칼만 필터와 기능 중복, 휩소 증가)
4. **와치독 `vacc_vel / vacc_acc` 속도·가속도**: OOS CAGR `+32.9%`, OOS Calmar `0.510` (단기 노이즈 반응으로 비용·변동성 증가)
5. **와치독 `3_돈치안채널 돌파` (20일 고가 돌파)**: OOS CAGR `+34.1%`, OOS Calmar `0.527` (Box2 돌파와 중복, 고점 추격)
6. **와치독 `4_변동성압축돌파` (`stdev` 축소→확대)**: OOS CAGR `+34.5%`, OOS Calmar `0.533` (TTM 스퀴즈와 중복)
7. **트레이딩뷰 `SuperTrend(10,3)` 하락 감속**: OOS CAGR `+30.9%`, OOS Calmar `0.509` (MDD 소폭 감소 대비 CAGR `-6.8%p` 과다 손실)
8. **트레이딩뷰 `CMF(20) > +0.08` 자금유입 가속**: OOS CAGR `+34.4%`, OOS Calmar `0.532` (일봉 ETF 거래량 노이즈로 OOS Calmar 하락)
9. **트레이딩뷰 `CMF(20) < -0.10` 자금이탈 감속**: OOS CAGR `+30.0%`, OOS Calmar `0.464` (강세장 눌림목 조기 축소)
