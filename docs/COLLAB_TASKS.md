# Collaboration Task Board (`COLLAB_TASKS.md`)

> **Antigravity × Claude Code** 공유 작업 보드입니다.  
> 작업 착수 전 최신 `origin/main`과 `gh pr list`를 확인하고, [`AGENTS.md`](../AGENTS.md) 및 [`DECISIONS.md`](DECISIONS.md) 불변식을 준수하세요.

---

## 역할 분담 & 충돌 방지

| 영역 | 담당 | 주요 경로 | 브랜치 규칙 |
|---|---|---|---|
| 아키텍처·대시보드·운영 | **Antigravity** | `index.html`, `assets/`, `.github/workflows/`, 협업·스펙 문서, PR 통합 검수·머지 | `feat/antigravity-*`, `fix/antigravity-*`, `chore/antigravity-*` |
| 퀀트 엔진·검증·테스트 | **Claude Code** | `src/usuk_quant/`, 백테스트·실행 엄밀성, 브로커·달력 연동, `tests/`, 독립 코드 리뷰 | `claude/*`, `feat/claude-*`, `fix/claude-*` |

- 한 에이전트의 열린 PR이 수정 중인 파일은 머지 전까지 다른 에이전트가 수정하지 않습니다.
- 코드·문서 PR에는 불가피한 경우가 아니면 `data/dashboard_snapshot.json`, `data/champions.json`, `data/*.jsonl`을 포함하지 않습니다.

---

## 열린 PR 큐

| PR | 브랜치 | 담당 | 내용 | 상태 |
|---|---|---|---|---|
| **#7** | `claude/youthful-franklin-1rwk53` | Claude Code | `exchange_calendars` 거래소 달력 + `purgedcv` PBO/200일선 승격 관문 | 리뷰 완료 · 머지 대기 |
| **#1** | `feat/codex-uk-alpha` | Codex (레거시) | PR #2–#6 이전 분기 기반 변경 — 대체·충돌 상태 | 종료/보관 여부 사용자 확인 대기 |

---

## 진행 예정 트랙

### Track A — Claude Code 주도 (백엔드·퀀트 엄밀성)
- [ ] **PBO 과최적화 확률 개선**: 현재 5종목 실측 PBO(37~71%)를 승격 기준(`<= 20%`) 이하로 낮추기 위한 탐색 공간 축소 및 구조 개선 연구 (기준선 완화 금지)
- [ ] **`SOXL` OOS 200일선 열위 및 영국 ETP 체결 품질 분석**: `SOXL`이 OOS에서 200일선 규칙에 뒤지는 원인 규명, 야후 `QQQ5.L`·`SMH3.L` 거래량 0(시가=종가) 바 영향 검토
- [ ] **63거래일 실시간 포워드 원장 검증**: `signal_ledger.jsonl` 무백필 `t+1` 시가 체결 성과 누적 점검

### Track B — Antigravity 주도 (아키텍처·대시보드·운영)
- [ ] **엔진·스냅샷 경량화 재적용** (PR #7 머지 후): 미사용 코드/설정 정리, GA 배열 캐싱, `dashboard_snapshot.json` 경량화, 중복 ML 연산 제거 (이전 `Dec 26` 로컬 최적화 stash 참고 후 최신 `main` 기준으로 재적용)
- [ ] **대시보드 엄밀성 UI 반영**: 다음 날 시가 체결 기준, 200일선 벤치마크 비교, PBO 승격 관문 상태를 대시보드에 명확히 표시
- [ ] **워크플로우·브로커 운영**: GitHub Actions 스케줄·동시성 점검 및 KIS 해외 모의투자 등록 시 연동 활성화

---

## 실험 Keep / Discard 프로토콜
1. **단일 가설**: 한 번에 1개의 명확한 가설만 검증하며, 착수 전 [`DECISIONS.md`](DECISIONS.md)의 `Rejected` 및 8~10번 항목(`t+1` 시가 체결, 예약 자동 승격 중단, 반도체 급락 매수 상한)을 확인한다.
2. **무누수 기준**: 모든 백테스트·평가는 `next_open_returns` 기준이며 OOS를 반복 채점해 승격에 쓰지 않는다.
3. **판정 & 기록**:
   - **Keep**: 단위/계약 테스트와 승격 관문을 모두 통과하고 근거가 재현 가능한 경우만 PR로 유지한다.
   - **Discard**: 성과 미달·과최적화 시 즉시 되돌리고 원인을 [`DECISIONS.md`](DECISIONS.md) `Rejected`에 간결히 기록한다.
