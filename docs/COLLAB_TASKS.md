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
- 12/26 로컬 최적화 stash(`next_open_returns` 이전 코드)는 회귀 방지를 위해 폐기 완료했습니다.

---

## PR 현황

| PR | 브랜치 | 담당 | 내용 | 상태 |
|---|---|---|---|---|
| **#25** | `fix/codex-paper-order-recovery` | Codex (검수·머지: Antigravity) | 한투 중복 주문·미체결 매도대금 차단, 체결 대조·체크포인트, IBKR 모의전용 고정 (DECISIONS #18) | **머지 완료** (`main`) |
| **#24** | `fix/codex-forward-checks` | Codex (검수·머지: Antigravity) | 최초 신호 동결, T+1 채점 완료일 기준 63일 검증, 원자적 발행, ML 병렬화, 모바일 UI (DECISIONS #19) | **머지 완료** (`main`) |
| **#23** | `claude/youthful-franklin-1rwk53` | Claude Code (검수·머지: Antigravity) | 단일·동일 후보 PBO 방어(`len<2 → 1.0`) | **머지 완료** (`main`) |
| **#22** | `claude/youthful-franklin-1rwk53` | Claude Code | 통합 비중 방식 비교 진단(#17) · 레버리지 노출 상한 기각(`Rejected` #7) | **머지 완료** (`main`) |
| **#21** | `claude/youthful-franklin-1rwk53` | Claude Code | IBKR 가상 장부 `T+1` 시가 체결 통일 (DECISIONS #16) | **머지 완료** (`main`) |
| **#20** | `chore/antigravity-ibkr-early-cron` | Antigravity | IBKR Actions 지연 대비 이른 예약 슬롯(`02:15`·`05:15 UTC`) 추가 | **머지 완료** (`main`) |
| **#19** | `claude/youthful-franklin-1rwk53` | Claude Code | IBKR 폐장·휴장일 체결 차단 (`is_market_open`) | **머지 완료** (`main`) |
| **#17·#18** | `fix/antigravity-ml-live-window-and-bss` 등 | Antigravity | ML 실전 학습 창(`1500d`) 통일 + BSS 노출 (DECISIONS #15) | **머지 완료** (`main`) |
| **#7–#16** | `claude/*`, `*-antigravity-*` | Claude Code × Antigravity | 거래소 달력·PBO 관문·27조합 고정 격자 전환·스냅샷 경량화·UI 정비 | **머지 완료** (`main`) |
| **#1** | `feat/codex-uk-alpha` | Codex (레거시) | PR #2–#6 이전 분기 기반 변경 — 대체·충돌 상태 | **종료** (사용자 결정, 브랜치 보존) |

---

## 진행 예정 트랙

### Track A — 퀀트 엔진·실행 엄밀성 (`src/usuk_quant/`)
- [x] **KIS 주문 거절·중복 전송·미체결 매도대금 차단 및 체결 대조 복구** (`kis_paper.py`, `paper_ledger.py`): PR #10 · PR #25 완료 (DECISIONS #18)
- [x] **IBKR 가상 장부 폐장 차단 · `T+1` 시가 체결 · 모의전용 고정** (`ibkr_broker.py`, `run_ibkr_paper.py`): PR #19 · #21 · #25 완료 (DECISIONS #16, #18)
- [x] **PBO 과최적화 확률 개선**: 유전 진화를 고정 격자 탐색으로 교체 (평균 PBO 67% → 18%, 한도 20% 유지) → DECISIONS #14
- [x] **최초 신호 동결 · 채점 완료일 기준 63일 검증 · 원자적 발행 · ML 병렬화**: PR #24 완료 (DECISIONS #19)
- [ ] **63거래일 실시간 포워드 원장 검증**: `signal_ledger.jsonl` 무백필 `T+1` 시가 채점 완료일 누적 점검

### Track B — 대시보드·문서·운영 (`index.html`, `assets/`, `.github/workflows/`)
- [x] **KIS 모의매매 워크플로우 중단(사용자 결정)**: `kis_paper_trader.yml` GitHub 비활성화 유지 (별도 승인 전 재활성화·실주문 금지)
- [x] **IBKR 이른 예약 슬롯 추가 & 대시보드 UI/모바일 정비**: PR #9 · #12 · #14 · #15 · #20 · #24 완료
- [ ] **워크플로우·운영 모니터링**: 일간 신호 발행(`daily_evolve.yml`) 및 IBKR 5종목 가상 장부(`ibkr_paper_trader.yml`) 정상 동작 점검

---

## 스냅샷 인터페이스 합의안 (Antigravity → Claude Code)

### 1. PBO / 200일선 관문 필드 스펙 (`assets.<key>.evolution` 및 선택적으로 `data/champions.json[key]`)
- `search_pbo`: `float | null` (`0.0..1.0`, 미측정·구 Champion은 `null`)
- `max_pbo`: `float` (기본 `0.20`, `EVOLUTION_POLICY["promotion_max_pbo"]`)
- `beats_sma200`: `bool | null` (`OOS`에서 `sma200` 대비 Sharpe·Calmar 모두 상회 시 `true`, 미측정은 `null`)

### 2. 대시보드 미사용 스냅샷 필드 목록 (`2,416 KB → ~920 KB`, 약 `-62%`)
- `data/dashboard_snapshot.json` 직렬화: `indent=2` → `separators=(",", ":")` (약 `-1,180 KB`)
- `assets.*.(actual|extended)_backtest.markers[*]`: UI는 `date`, `side`만 사용 (`tag`, `price`, `new_weight`, `pnl_pct`, `reason`은 `trades` 중복, 약 `-280 KB`)
- `assets.*.(actual|extended)_backtest.series.is_synthetic`: UI 참조 0건 (약 `-28 KB`)
- `assets.*.evolution.challenger_genome`: UI 참조 0건 (약 `-6.5 KB`)
- `assets.*.evolution.generation_count`: UI 참조 0건 (`generation_curve.length` 사용)

---

## 공동 준수 원칙 & 실험 Keep / Discard
- PBO 한도 `20%`를 결과에 맞춰 올리지 않기 (`5종목 37~71%` 유지)
- 자동 승격 예약 되살리지 않기, `data/champions.json` 수동 변경 금지
- OOS 성적을 보고 파라미터를 고르지 않기 (모든 평가는 `next_open_returns` 기준)
- Keep: 단위/계약 테스트와 승격 관문을 모두 통과하고 근거가 재현 가능한 경우만 PR 유지 / Discard: 즉시 되돌리고 [`DECISIONS.md`](DECISIONS.md) `Rejected`에 기록
