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
- **결정**: `run_full_pipeline`이 `dashboard_snapshot.json`을 디스크에 쓰기 직전 `validate_snapshot_invariants()`를 호출해 스키마·유한수·비중 범위를 검증([`pipeline.py`](../src/usuk_quant/pipeline.py)). 초기의 `alpha_cagr_pct > 0` 조건은 8번에서 폐기.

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

### 7. PRISM-INSIGHT 정밀 분석 기반 5대 클린룸 업그레이드
- **결정**:
  1. **Dual-Index O'Neil Market Pulse (`SPY+QQQ` 분산일·FTD)** ([`market_pulse.py`](../src/usuk_quant/indicators/market_pulse.py), [`genome.py`](../src/usuk_quant/engine/genome.py)): 5종목 16년·OOS 아블레이션에서 `CORRECTION` 감속(`M1~M3`)과 약세장 강제 FTD 진입(`M4~M5`)은 V자 반등 훼손으로 탈락했으나, **강세추세 내 Follow-Through Day 복귀 가속(`pulse_ftd_boost`)**은 16y CAGR(`+48.20%→+48.43%`), OOS CAGR(`+39.57%→+41.03%`), OOS MDD(`-69.63%→-69.29%`), OOS Calmar(`0.600→0.621`)를 동시 개선해 중립 기본값(`0.00`)으로 유전 진화에 정식 통합.
  2. **별도 위기전용 인버스 헷지 레인 (`SQQQ` 코어 분리 장부)** ([`inverse_lane.py`](../src/usuk_quant/engine/inverse_lane.py)): 코어 정배율 계좌와 완전 분리. 평소 97.9% BIL 현금 대기 후 `Dual Pulse CORRECTION + VIX≥22 + QQQ<SMA50 + 10일선 실패반등 재이탈` 시에만 단기 진입하고 `3일 무진전 청산 · -10% 손절 · +28% 익절 · 최대 15일`로 운용 → 16년 순수현금 CAGR `+0.32%`(BIL `+1.76%`), OOS 순수 `+1.80%`(BIL `+5.81%`), 손익비 `4.89x`, 2020 `+43.7%`, 2022 `+27.7%` 달성.
  3. **결정론적 시그널(트리거) 품질 자가 감사 & 대시보드 UX** ([`backtester.py`](../src/usuk_quant/engine/backtester.py), [`index.html`](../index.html), [`app.js`](../assets/app.js)): 진입 태그별 승률·손익비·기대값·평균 보유일·180일 안정성 집계, 차트 기간 필터(`1M/3M/6M/1Y/3Y/ALL`), 상단 Market Pulse 배지, 운영 보고서 패널 추가.
  4. **`Stance` (`stance/1`) 무백필 외부 리더보드 연동** ([`stance_client.py`](../src/usuk_quant/execution/stance_client.py), [`sync_stance.py`](../scripts/sync_stance.py)): 증권사 키 없이 `TQQQ·SOXL` 목표 비중만 선언. `STANCE_API_KEY` 시크릿 등록 시 자동 가동.
  5. **텔레그램 데일리 브리핑 & 가설 사전등록 레지스트리** ([`telegram_notifier.py`](../src/usuk_quant/execution/telegram_notifier.py), [`send_telegram_brief.py`](../scripts/send_telegram_brief.py), [`daily_evolve.yml`](../.github/workflows/daily_evolve.yml)): `TELEGRAM_BOT_TOKEN`·`TELEGRAM_CHAT_ID` 등록 시 자동 발송.

### 8. 다음 날 시가 체결 + `alpha > 0` 발행 조건 폐기
- **배경**: 기존 백테스트는 `t` 종가로 계산한 신호를 같은 `t` 종가에 체결해 밤사이 갭을 공짜로 얻었음. 또한 전략이 단순 보유에 지면 스냅샷 발행이 중단되어 이긴 결과만 남는 구조였음.
- **결정**: 백테스트·진화 점수·포트폴리오·SQQQ 레인·실시간 채점을 모두 `t+1` 시가 체결로 통일([`backtester.py`](../src/usuk_quant/engine/backtester.py)의 `next_open_returns`). 포트폴리오 주문은 해당 종목 시장이 휴장이면 다음 개장일까지 대기. 알파는 음수여도 발행.
- **주의**: 이 문서의 8번 이전 수치와 아래 가설 원장(`H-2026-*`)은 모두 종가 체결 기준이므로 새 수치와 직접 비교하지 말 것.
- **영향(2026-12-28 시세)**: OOS CAGR TQQQ `55.1%→33.0%`, SOXL `39.5%→18.3%`, SOXL.L `27.1%→11.9%`, SMH3.L `41.9%→47.9%`, QQQ5.L `45.6%→67.9%`. `H-2026-08` SQQQ 레인은 16y 순수 CAGR `+0.32%→-2.67%`, 손익비 `4.89→1.81`로 채택 기준 미달(`OBSERVE_ONLY` 자동 강등).
- **한계**: 야후의 `QQQ5.L`·`SMH3.L` 바 중 약 1/3은 거래량 0에 시가=종가라, 해당 일의 영국 체결은 사실상 종가 체결로 계산됨.

### 9. 예약 자동 연구·승격 중단 (Champion 고정)
- **배경**: `offhours_research.yml`이 평일 장외·주말마다 같은 OOS 구간을 다시 채점해 승격하면서 OOS가 사실상 학습 데이터가 됨. OOS를 보지 않은 진화 15회의 OOS CAGR 평균은 약 `18%`로, 당시 Champion의 약 `41%`에 크게 못 미침(종가 체결 기준).
- **결정**: 예약 실행을 제거하고 수동 실행만 유지. Champion은 고정하고 실시간 원장(`signal_ledger.jsonl`) 성과로만 평가. 예약 재도입은 `test_no_workflow_promotes_champions_on_a_schedule`이 차단.

### 10. 반도체 3종목 급락 매수 30% 상한 (`dip_weight_cap`)
- **배경**: 하락 추세의 급락 매수가 실패하면 한 번에 크게 잃음(다음 날 시가 체결 기준 최악 매매: `SOXL` `-19%`, `SOXL.L` `-36%`, `SMH3.L` `-29%`).
- **결정**: `SOXL`·`SOXL.L`·`SMH3.L`의 하락 추세 급락·공포 매수 비중을 30%로 제한. 진화 유전자가 아닌 종목별 위험 한도([`config.py`](../src/usuk_quant/config.py))로 두어 진화가 되돌릴 수 없게 함. `TQQQ`·`QQQ5.L`은 상한 시 CAGR이 크게 줄고 MDD가 개선되지 않아 제외.
- **영향(2026-12-28 시세, 16y CAGR / OOS CAGR / 16y MDD)**: SOXL `34.7→31.0%` / `18.3→17.3%` / `-85.7→-85.7%`, SOXL.L `30.0→28.8%` / `11.9→17.2%` / `-91.9→-88.5%`, SMH3.L `40.8→40.0%` / `47.9→54.9%` / `-67.6→-66.4%`. 통합 포트폴리오 MDD `-75.3→-70.3%`, CAGR `60.5→60.8%`.
- **한계**: 수익 개선이 아니라 손실 제한 목적. 종목당 매매가 21~23회뿐이라 OOS 개선은 근거가 약함.

### 11. 승격 관문 강화: 200일선 비교 + 과최적화 확률(PBO)
- **배경**: 3~5배 상품의 단순 보유는 너무 쉬운 비교 상대. TQQQ 전략 후보 100개로 시험하니 과거 1등이 이후 중간 이하로 떨어질 확률이 `54%`로, 학습 구간 성적만으로는 좋은 전략을 고르지 못함.
- **결정**: 기존 조건에 더해 (1) OOS에서 같은 종목의 200일선 규칙을 Sharpe·Calmar 모두 이기고, (2) 이번 탐색에서 시도한 전략 전체의 PBO가 `20%` 이하일 때만 승격. PBO는 학습 구간만으로 계산(`purgedcv`)해 OOS를 추가로 소모하지 않음. 한도 20%는 실측 전에 정함.
- **실측(2026-12-28 시세, 시드 1)**: 5종목 PBO `37~71%`로 모두 한도 초과. 탐색 방식을 바꾸기 전에는 승격이 사실상 막힘. 한도를 결과에 맞춰 올리지 말 것.
- **참고**: 현 Champion 중 SOXL은 OOS에서 200일선에 뒤짐(Sharpe `0.59` vs `0.66`).

### 12. PBO가 높은 원인은 유전자 수가 아니라 탐색 방식 (연구 기록, 엔진 미변경)
- **방법**: 세 방식을 미리 정하고 학습 구간만으로 PBO 측정(`n_splits=12`, OOS 수치는 보지 않음). A 현행 38유전자 진화(시드 2개), B 핵심 6유전자만 진화(시드 2개), C 200일선·변동성 목표·급락 매수 비중 3유전자의 27칸 고정 격자.
- **결과(5종목 평균 PBO)**: A `0.67`, B `0.71`, C `0.21`. 유전자 수만 줄이면 효과가 없음. 진화는 비슷한 전략을 반복해 1등을 고르는 구조라 우연에 약함.
- **한계**: C도 구간 분할 수(8/12/16)에 따라 SOXL `0.13~0.38`처럼 흔들려 모든 종목이 `20%` 이하라고 할 수 없음. 급락 매수를 뺀 9칸 격자는 TQQQ `0.50`으로, C의 구별력은 상당 부분 "급락 매수를 하느냐"에서 나옴. 한도를 맞추려고 격자를 다시 고르지 말 것.

### 13. SOXL 열위 원인 · 영국 시가 품질 (진단 기록, 파라미터 미변경)
- **SOXL(OOS, 200일선 대비 누적 로그수익)**: 함께 보유할 때 비중 조절은 `+55%p`지만, 손절·방어로 비운 날 `-33%p`, 급락·바닥전환 매수 `-19%p`, 둘 다 현금인 날(체결 하루 차이·비용) `-13%p`. 손실은 2025년(`-38%p`)에 몰림. OOS를 보고 규칙을 고치는 셈이 되므로 변경하지 않음.
- **영국 거래량 0 봉**: `QQQ5.L`은 2022-12~2024-08, `SMH3.L`은 2021-12~2024-04에 몰려 있고 시가=고가=저가=종가. 미국 **당일** 종가 수익률과 상관 `0.99`/`0.89`로, 런던 체결가가 아니라 미국 종가 기준 평가액으로 보임. 시그널보다 늦은 값에 체결하는 것이라 미래 누수는 아니지만 실제로 살 수 있던 가격도 아님.
- **해석**: 실제 시가가 있는 2025년 이후만 보면 Champion CAGR/MDD는 `QQQ5.L` `61%/-61%`, `SMH3.L` `34%/-66%`(200일선은 `56%/-75%`). 영국 종목 성과는 2025년 이후 구간을 우선해 볼 것.

### 14. 유전 진화 폐기, 고정 격자 탐색으로 교체 (사용자 결정, 2026-12-29)
- **결정**: 12번 결과에 따라 새 전략 후보를 200일선 기준(150/200/220)·변동성 목표(0.7/1.0/1.4배)·급락 매수 비중(0/50/100%)의 고정 27조합에서만 고름. 나머지 지표는 끔. 반도체 3종목은 급락 매수 상한 30% 때문에 50%와 100%가 같은 전략이 되어, 중복을 뺀 18조합. 선택 기준은 PBO 계산과 같은 학습 구간 Sharpe.
- **함께 제거**: 유전 연산·MAP-Elites·적합도 함수, 반복 연구 세션과 `offhours_research.yml`. 같은 데이터에서는 항상 같은 답이 나와 반복할 이유가 없음. 과거 연구 기록(`research_memory.jsonl`)은 읽기 전용으로 보존.
- **첫 심사(2026-12-28 시세)**: 승격 0건. PBO는 TQQQ `20.9%`, SOXL `11.8%`, QQQ5.L `28.7%`, SOXL.L `10.4%`, SMH3.L `18.2%`(평균 `18%`). TQQQ 후보는 OOS CAGR `41.7%`로 Champion `33.0%`보다 높지만 PBO가 한도를 근소하게 넘어 탈락, 나머지는 OOS에서 200일선을 이기지 못함.
- **주의**: 한도에 근접한 TQQQ를 통과시키려고 한도·격자·구간 분할 수를 바꾸거나, 통과할 때까지 날마다 다시 심사하지 말 것. 현 Champion과 일간 신호는 이 변경의 영향을 받지 않음.

### 15. ML 최종 실전 학습 창 통일 (`max_train_window=1500`) + Brier Skill Score(BSS) 투명 노출 (2026-12-30)
- **배경**: ML 시스템 점검에서 두 가지 보완점이 확인됨. (1) 워크포워드 검증 구간(`probs[:-1]`)은 최근 `1,500`거래일(약 6년) 롤링 창으로 학습하는 반면, 오늘 실전 예측(`probs[-1]`)은 제한 없이 16년 전체를 학습하고 있었음. 최근 30거래일(`SOXL.L` 15일) 재계산에서 실전 확률과 워크포워드 확률의 평균 차이는 Meta-ML의 경우 전 종목에서 줄었으나(`6.5~8.5%p → 0.7~2.9%p`), Primary는 `QQQ5.L`(`5.3→4.4`)·`SMH3.L`(`8.6→2.9`)만 줄고 `TQQQ`(`3.7→4.6`)·`SOXL`(`4.8→5.2`)·`SOXL.L`(`4.2→4.9`)은 소폭 증가함. 따라서 변경 근거는 "점프 해소"가 아니라 **검증과 실전의 학습 조건 일치**이며, 같은 기간 목표 비중이 달라진 날은 `0일`임. (2) Primary ML(20일 안전복리)의 `y=1` 기본비율이 `71~85%`로 쏠려 있어 절대 Brier(`0.129~0.211`)만 보면 양호해 보이지만, 기본비율 상수 예측 대비 Brier Skill Score(`BSS`)는 5종목 모두 음수(`-0.007 ~ -0.031`)인 반면 10일 손절생존 Meta-ML은 전 종목 `BSS +0.110 ~ +0.175`를 기록함. Meta-ML의 BSS는 수익이 아니라 **10일간의 낙폭·변동성 안전 여부**에 대한 예측력임.
- **결정**:
  1. Primary ML·Meta-ML의 최종 실전 학습에도 워크포워드와 동일한 `max_train_window=1500` 및 `max(horizon, embargo)` 엠바고를 적용([`ml_predictor.py`](../src/usuk_quant/evolution/ml_predictor.py)의 `_live_train_mask`).
  2. 스냅샷(`ml_report`)과 진화 탭 UI([`app.js`](../assets/app.js))에 `oos_base_rate`, `oos_brier_skill`, `meta_oos_base_rate`, `meta_oos_brier_skill`을 함께 기록·표시하고 `validate_snapshot_invariants`로 검증([`pipeline.py`](../src/usuk_quant/pipeline.py)).
  3. 현 Champion 고정 원칙(9번)에 따라 `ACTIVE/SHADOW` 게이트 임계값 자체는 바꾸지 않고, `BSS <= 0` 시 사유 문구에 `기본비율 대비 캘리브레이션 주의`를 병기해 착시를 차단.

### 16. IBKR 가상 장부를 백테스트와 같은 `T+1` 시가 체결로 통일 (2026-12-31)
- **배경**: 가상 장부가 신호일 **종가**에 체결한 것으로 기록해 밤사이 갭이 빠졌고, 양 시장 폐장 중에도 체결을 기록함(2026-12-26 토요일 2건, PR #19에서 차단).
- **결정**: 체결가는 신호일 다음 거래일의 야후 시가 ± 비용(US 10bp / UK 25bp). 당일 시가가 없거나 거래량이 0이면 다른 가격으로 대신하지 않고 다음 실행으로 미룸. `realized_slippage_bps`는 시가 대비로만 재고, 신호 종가→시가 변동은 `overnight_gap_bps`(양수 = 불리)로 따로 기록.
- **6% 갭 상승 추격 방지는 장부에 적용하지 않음**: 백테스트에 없는 규칙이고, 2025년 이후 거래일의 `2~16%`(TQQQ 1.6%, SOXL.L 16.1%)가 해당돼 켜면 장부가 백테스트와 어긋남. 켜려면 백테스트에서 먼저 검증할 것.
- **주의**: 이전 체결 4건은 종가 기준이며 이후 잔고와 이어져 있어 수정하지 않음. `fill_date`가 없는 기록이 구 방식임.

### 17. 통합 포트폴리오 빈자리 채우기 방식 비교 (진단 기록, 엔진 미변경, 2026-12-31)
- **배경**: 2026-12-29 신호에서 TQQQ가 현금으로 빠지자 `portfolio.py`가 빈자리를 채우며 QQQ5.L을 `27%→75%`로 늘려, 나스닥100 실질 노출이 약 `280%→375%`로 커짐.
- **비교**(`master_us_uk`, 2010-11~2026-12, `T+1` 시가·비용 반영, OOS는 2022-02-25 이후):

| 방식 | 16년 CAGR / MDD / Sharpe | OOS CAGR / MDD / Sharpe | 연 비용 |
|---|---|---|---|
| 현재 | `60.2%` / `-70.3%` / `1.01` | `46.5%` / `-70.3%` / `0.83` | `6.3%` |
| 같은 지수 안에서는 안 채움 | `60.3%` / `-71.3%` / `1.06` | `54.9%` / `-71.3%` / `0.93` | `4.4%` |
| 전혀 안 채움(5칸 고정) | `51.4%` / `-65.1%` / `1.00` | `47.2%` / `-65.1%` / `0.87` | `3.2%` |
| 레버리지 노출 상한 300% | `52.9%` / `-65.2%` / `0.98` | `40.8%` / `-65.2%` / `0.79` | `5.4%` |

- **결정**: 현재 방식 유지. "같은 지수 안에서는 안 채움"은 **관찰 후보**로만 둠. Sharpe 우위 확률이 `80%`(OOS `75%`, 21일 블록 부트스트랩)에 그치고, OOS 우위는 2026년 한 해에서 나옴(2026년을 빼면 Sharpe `0.83`으로 같고 CAGR은 `46.0%` vs `44.3%`로 현재가 높음). 확실한 차이는 비용과 변동성 감소뿐이며 MDD는 줄지 않음.
- **배경 사례는 전형적이지 않음**: 같은 지수의 종목이 빠졌는데 노출이 늘어난 77일 이후 20일 수익은 `71%`에서 현재 방식이 더 나았음(구간이 겹쳐 독립 표본은 아님).
- **주의**: OOS 수치만 보고 후보를 채택하지 말 것. 영국 종목의 상장 전 구간은 합성 데이터임.

### 18. 한투 VTS 주문 전 체크포인트·체결 대조 복구 및 IBKR 시가 모의전용 고정 (PR #25, 2027-01-02)
- **배경**: 주문 응답 유실 시 중복 전송, 원장 손상 시 빈 계좌 초기화, 미체결 매도대금 선사용, 부분 체결 중복 집계, 그리고 실제 주문 전송이 없는 IBKR 경로의 `IBKR_SUBMITTED` 오표시 위험이 확인됨.
- **결정**:
  1. 원장 잠금(`ledger_lock`)과 임시 파일 `fsync` 교체(`write_ledger`)를 도입하고, 손상·누락된 기본 원장에서는 신규 주문을 즉시 중단([`paper_ledger.py`](../src/usuk_quant/execution/paper_ledger.py)).
  2. 한투 VTS는 전송 직전 `PENDING_KIS_VTS` 의도를 먼저 커밋·푸시(`--checkpoint-git`)하고, 다음 실행에서 `VTTS3035R` 주문·체결 내역과 대조해 누적 체결량 교체·미체결 매수금 예약(`reserved_cash_usd`)·미확인 시 신규 주문 차단을 수행([`kis_paper.py`](../src/usuk_quant/execution/kis_paper.py), [`PAPER_ORDER_RECOVERY.md`](PAPER_ORDER_RECOVERY.md)).
  3. IBKR 세션은 시가 모의체결 전용으로 고정(`IBKR_DRY_RUN=false` 요청 시 즉시 오류)하고 항상 `DRY_RUN_FILLED`만 기록([`ibkr_broker.py`](../src/usuk_quant/execution/ibkr_broker.py)).
- **운영 주의**: 한투 `kis_paper_trader.yml`은 사용자 결정으로 GitHub에서 비활성화 상태 유지(별도 승인 전까지 주문 전송·재활성화 금지).

### 19. `T+1` 포워드 최초 신호 동결·채점 완료일 63일 기준 및 ML 병렬화 (PR #24, 2027-01-02)
- **배경**: 같은 날 재실행 시 `signal_ledger.jsonl` 최초 신호가 덮어씌워질 수 있었고, 63거래일 검증 진척도가 실제 채점 완료일이 아닌 선언일 기준으로 계산되었으며, 스냅샷 검증 실패 전 원장이 먼저 덮이는 구조였음.
- **결정**:
  1. `record_daily_signals`를 최초 선언 보존(`setdefault`)으로 변경하고 손상된 JSONL 행 무시 제거([`ledger.py`](../src/usuk_quant/evolution/ledger.py)).
  2. 63거래일 진척도·`OFFICIAL_VERIFIED` 판정을 실제 `T+1` 채점이 끝난 `graded_days_count` 기준으로 통일하고, 대시보드 채점 전 표기를 `—`·`채점 대기`로 개선([`live_tracker.py`](../src/usuk_quant/evolution/live_tracker.py), [`app.js`](../assets/app.js)).
  3. `_staged_file`로 스냅샷 불변식 검증 통과 후에만 원장·스냅샷을 원자 교체하고, `evolve=False` 모드에서 `champions.json`을 완전 동결하며, 독립 ML 10개 모델을 `joblib`(`loky`, `inner_max_num_threads=1`)로 병렬 학습해 일간 계산 시간을 단축(34.4s → 21.9s, 전략·비중 완전 동일)([`pipeline.py`](../src/usuk_quant/pipeline.py)).

---

## Hypothesis Registry (가설 사전등록 · 실증 판정 원장)

| ID | 날짜 | 가설 | 사전 통과 기준 | 16년 / OOS 실증 결과 | 판정 | 롤백 / 비고 |
|---|---|---|---|---|---|---|
| `H-2026-01` | 2026-12-25 | 자체 무누수 공포탐욕 극단반등(`C_FEAR_BOOST`) | 5종목 OOS Calmar·실상장 CAGR 개선 | OOS Calmar `0.527→0.570`, 5/5 실상장 CAGR ↑ | **ADOPTED** | `fg_fear_floor=0.0` |
| `H-2026-02` | 2026-12-25 | 와치독·TV 11지표 중 `CHOP14` 감속 + `ADX14/DI+` 가속 | 5종목 OOS CAGR & Calmar 동시 개선 | OOS CAGR `+35.4%→+37.3%`, Calmar `0.549→0.568` (나머지 9종 탈락) | **ADOPTED** | `chop14_dampen=1.0, adx14_boost=0.0` |
| `H-2026-03` | 2026-12-25 | 10일 손절생존 Meta-Labeler + Micro-GA + 2-Expert MoE | 5/5 ML ACTIVE (AUC ≥ 0.55) & TQQQ OOS 개선 | Meta AUC `0.729~0.755` (5/5 ACTIVE), TQQQ `+55.4%` 승격 | **ADOPTED** | `meta_weight=0.0, moe_calm_boost=0.0` |
| `H-2026-04` | 2026-12-26 | Dual Market Pulse `CORRECTION` 비중 감속(`M1~M3`) | OOS Calmar ≥ `0.600` & OOS CAGR 유지 | OOS CAGR `+39.57%→+31.08%`, Calmar `0.600→0.481` | **REJECTED** | 기존 VIX/SMA200 방어와 중복, V자 반등 훼손 |
| `H-2026-05` | 2026-12-26 | Dual Market Pulse 약세장 강제 FTD 진입(`M4~M5`) | OOS CAGR > `+39.57%` & MDD 악화 없음 | OOS CAGR `+39.57%→+37.99%`, MDD `-70.47%` | **REJECTED** | 하락장 실패 FTD 함정 |
| `H-2026-06` | 2026-12-26 | Dual Market Pulse 강세추세 내 **FTD 복귀 가속(`M6`)** | 16y·OOS CAGR & Calmar 동시 개선 | 16y `+48.20%→+48.43%`, OOS `+39.57%→+41.03%`, MDD ↓, Calmar `0.600→0.621` | **ADOPTED** | `pulse_ftd_boost=0.0` |
| `H-2026-07` | 2026-12-26 | 별도 `SQQQ` 인버스 단순 이탈 + 타이트 손절(`-5~6%`) | 16y·OOS 순수현금 CAGR > 0 & Payoff ≥ 2.0 | 10종 모두 16y `-5.2% ~ -11.9%` 손실 (3배 ETF 노이즈에 승률 14~21%) | **REJECTED** | 3x 인버스에 5~6% 손절은 QQQ 1.7% 반등에 털림 |
| `H-2026-08` | 2026-12-26 | 별도 `SQQQ` **`CORRECTION + VIX≥22 + QQQ<SMA50 + 10일선 실패반등 재이탈` + 3일 무진전 청산** | 16y·OOS 순수 CAGR > 0, Payoff ≥ 2.0, 2020·2022 플러스 | 16y 순수 `+0.32%`(BIL `+1.76%`), OOS `+1.80%`(BIL `+5.81%`), Payoff `4.89x`, 2020 `+43.7%`, 2022 `+27.7%` (노출 `2.1%`, 14건) | **ADOPTED (SEPARATE SLEEVE)** | 코어 정배율과 완전 분리, 표본 14건 소규모 관측 병행 |
| `H-2026-09` | 2026-12-26 | 비상관 매크로 분산 **올웨더 `US+UK 75% + 금 추세(GLD>SMA100 & ROC20>0, else BIL) 25%`** (`D6`) | 16y·OOS Sharpe & Calmar 동시 개선 + MDD 대폭 축소 | 16y MDD `-66.4%→-51.8%`(**+14.6%p 방어**), 16y Calmar `0.79→0.83`, OOS Sharpe `0.91→0.99`, OOS Calmar `0.68→0.85`, 2022 `-35.3%→-21.6%` | **ADOPTED (`all_weather_macro`)** | 기존 4개 포트폴리오 보존, 5번째 올웨더 포트폴리오 추가 |
| `H-2026-10` | 2026-12-26 | 유휴 현금 `GLD + TLT` 장기국채 동일비중 분산(`D4`) | OOS Sharpe·Calmar 개선 | 2022~2024 금리상승기 장기국채 부진으로 OOS Calmar `0.68→0.66` 하락 | **REJECTED** | 장기국채(`TLT`) 제외, `GLD` 금 추세 + `BIL` 단기국채 조합 채택 |

---

## Rejected (실험 후 폐기 — 재시도 금지)

### 1. 하드 패닉 실드 / 스탑 래치 (`fast_crash_shield`, `stopped_latch`)
- **실패 이유**: 3x~5x 레버리지 ETF는 급락 바닥 직후 첫 2~3일 V자 반등에서 연간 수익의 상당 부분이 발생함. 쿨다운을 넘어 재진입을 잠그는 래치는 V자 반등을 놓쳐 CAGR을 크게 훼손함.
- **대안**: 유전 진화로 최적화되는 짧은 `post_stop_days` (1~4일) 쿨다운만 유지.

### 2. 하방 반분산(Downside-Semivol) 단일 타겟 전환
- **실패 이유**: 상승장 내 단기 급락에도 변동성 타겟이 과도하게 축소되어 `TQQQ`/`SOXL` 장기 복리 수익률이 하락함.

### 3. 무조건적 상시 양방향 스위칭 (`TQQQ ↔ SQQQ` 100% 전환)
- **실패 이유**: 일일 리셋 인버스 ETF의 구조적 음의 드리프트 + 강세장 중간 급락 시 V자 반등에 양방향 휩소(체감 6배 손실) + 런던장 시차·25bp 비용 누적.
- **대안**: `H-2026-08` 별도 분리 장부(`inverse_lane.py`)로 평소 98% BIL 대기·극단 위기 실패반등 시에만 제한 운용.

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

### 6. Market Pulse 조정장 감속(`M1~M3`) · 약세장 강제 FTD(`M4~M5`) · `SQQQ` 단순 이탈(-5~6% 손절)
- **실패 이유**: `H-2026-04`, `H-2026-05`, `H-2026-07` 참조. 3x~5x 레버리지 ETF에서는 조정장 진입 후 비중을 추가로 깎으면 V자 반등을 놓쳐 OOS Calmar가 급락(`0.600→0.481`)하며, `SQQQ` 단순 이탈 + 5~6% 손절은 일간 노이즈로 승률이 14~21%에 그쳐 16년 누적 손실.

### 7. 통합 포트폴리오 레버리지 노출 상한 (250% · 300% · 350%)
- **실패 이유**: 세 값 모두 16년·OOS Sharpe가 현재보다 낮음(16년 `0.96`·`0.98`·`1.00` vs `1.01`). 같은 변동성으로 맞추면 상한 250%(CAGR `45.5%`, MDD `-58.5%`)보다 현재 방식에 자금의 73%만 투입하는 편(`49.0%`, `-56.1%`)이 나음.
- **대안**: 위험을 줄이려면 상한이 아니라 투입 금액을 줄일 것. 상세는 Implemented 17번.
