# Codex 구현 가이드 (`CODEX_TASKS.md`)

> **역할 분담 (`AGENTS.md`)**: Antigravity가 `UsUkStock` 코어 엔진, 29-gene 진화 파이프라인, GitHub Pages 대시보드 및 일일 자동 진화 워크플로우를 구축했습니다.  
> **Codex**는 아래 마일스톤 순서대로 `feat/codex-<작업명>` 브랜치에서 백엔드 확장·실험·테스트 PR을 올려주세요.

---

## 작업 전 필수 확인
1. **브랜치 규칙**: `main` 직접 push 금지. 반드시 `feat/codex-<작업명>` 브랜치에서 작업 후 PR 생성.
2. **계약 준수**: `pytest -v` (특히 `test_zero_leakage_and_quant.py`의 7개 테스트)가 항상 전부 통과해야 함.
3. **검증 명령**:
   ```bash
   python -m py_compile $(git ls-files '*.py')
   pytest -v
   ```

---

## 현재 Codex 진행 상태

전략 승격은 같은 구간에서 기존 전략과 후보를 다시 계산한 결과로 결정한다.

- 완료: 안정 seed, underlying 지표 재사용, 진화 실험 지문/런타임 provenance, 전략
  미래 입력 교란 회귀 테스트, SOXL.L OOS 아블레이션 실행 및 champion v2 승격.
- 진행: TradingView 일봉 코어 진단 Pine과 live signal의 champion 설정 출력.
- 완료: Yahoo Finance 접근을 게시된 환경에서 확인했고, SOXL.L OOS와 UK 실제
  포트폴리오 비교가 모두 사전 승격 기준을 통과했다. 결과 JSON과 다음 가설은
  `docs/experiments/2026-12-27-soxl-volatility-ablation.md`에 보관했다.
- [207일 재계산과 5종목 진화 검증](experiments/2026-12-28-research-validation.md)을 완료했다.
- 일간 실행이 `research_lab.soxl_followup`에 2026-12-24 이후 첫 63거래일을 추적한다.
  거래일이 모이면 v1과 v2를 한 번 더 비교한다. TradingView 차트 컴파일과 수치 대조는 아직 확인하지 않았다.

## Milestone 1: 영국장 실상장 구간(2024~) 알파 부스트 연구 (`feat/codex-uk-alpha`)
- [x] `SOXL.L`(4x, 2024-04 상장) 및 `uk_turbo_actual`의 실상장 구간 OOS 아블레이션 실행
- [x] LSE `us_signal_lag_days=1` SOXL.L의 4x 변동성 목표를 28→20으로 조정하는 사전 정의 후보 검증
- [x] incumbent 대비 자산·UK 포트폴리오 OOS CAGR·Calmar 개선과 `alpha_cagr_pct > 0` 확인 후 `data/champions.json` version 2로 반영

## Milestone 2: 조건부 위기 전용 양방향 헷지 실험 (`feat/codex-crisis-hedge`)
- [ ] `src/usuk_quant/engine/backtester.py` 및 `genome.py`에 선택적 **위기 전용 인버스 헷지 모드(`SQQQ` / `SOXS`)** 추가 (기본값 비활성, 기존 `[0.0, 1.0]` 계약 보존)
- [ ] 3중 확정 조건(`underlying < SMA200` + `VIX > VIX3M` + `ML 안전확률 < 0.30`)에서만 최대 `30~50%` 한도로 인버스 헷지 전환하는 실험 스크립트(`scripts/ablation_crisis_hedge.py`) 작성
- [ ] `롱 ↔ BIL` 단방향 대비 CAGR/MDD/Sharpe 비교 리포트 생성

## Milestone 3: 텔레그램/디스코드 장마감 시그널 알림 (`feat/codex-alerts`)
- [ ] `src/usuk_quant/alerts/notifier.py`: `data/dashboard_snapshot.json`의 `today_signals`와 직전 `signal_ledger.jsonl`을 비교해 비중 변경(`|delta_weight_pct| >= 10%`) 또는 `PROMOTED` 발생 시 알림 메시지 포맷팅
- [ ] `.github/workflows/daily_evolve.yml`에 GitHub Secrets(`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 선택적) 연동 스텝 추가 (시크릿 미설정 시 안전하게 skip)
- [ ] `tests/test_alerts.py`: 네트워크 mock 기반 알림 포맷·스킵 로직 테스트

## Milestone 4: 실전 주문 브리지 (KIS / 모의투자) (`feat/codex-broker-bridge`)
- [ ] `gjhVV/stockList` 패턴을 참고한 `src/usuk_quant/execution/kis_bridge.py` (Dry-run 기본값, T+1 목표 비중 → 주문 수량 산출, 일일 손실 서킷 브레이커)
- [ ] `tests/test_execution_bridge.py`: 주문 수량 라운딩, 최소 리밸런싱 밴드(`min_rebalance_delta`), 서킷 브레이커 단위 테스트

---

## Autoresearch Keep/Discard 프로토콜 (`karpathy/autoresearch` × `ECC`)
1. **단일 가설**: 한 번에 1개의 명확한 가설만 수정한다.
2. **고정 예산 검증**: `python3 scripts/run_pipeline.py --mode evolve --generations 10 --population 28` 및 `pytest -v`를 실행한다.
3. **Keep / Discard 판정**:
   - **Keep**: OOS Calmar·CAGR이 기존 Champion을 상회하고 `pytest -v`가 전부 통과한 경우만 PR로 유지한다.
   - **Discard**: 성과가 정체/하락하면 즉시 `git reset`하고 실패 원인을 [`docs/DECISIONS.md`](DECISIONS.md)의 `Rejected`에 3줄로 기록한다.
