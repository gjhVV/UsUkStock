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
| **#10** | `claude/youthful-franklin-1rwk53` | Claude Code | KIS 거절 주문 수정, PBO 필드·스냅샷 경량화(2.4→0.97MB), DECISIONS #12·#13 | **머지 완료** (`main`) |
| **#9** | `fix/antigravity-kis-schedule-and-research-ui` | Antigravity | KIS 예약 시각 조정, 연구실 아카이브 문구 교정, PBO 관문 UI | **머지 완료** (`main`) |
| **#7** | `claude/youthful-franklin-1rwk53` | Claude Code | `exchange_calendars` 거래소 달력 + `purgedcv` PBO/200일선 승격 관문 | **머지 완료** (`main`) |
| **#1** | `feat/codex-uk-alpha` | Codex (레거시) | PR #2–#6 이전 분기 기반 변경 — 대체·충돌 상태 | **종료** (사용자 결정, 브랜치 보존) |

---

## 진행 예정 트랙

### Track A — Claude Code 주도 (`src/usuk_quant/` 엔진·엄밀성)
- [x] **KIS 주문 거절 버그 수정** (`execution/kis_paper.py`): 응답 `rt_cd`를 확인해 거절 주문이 `SUBMITTED_KIS_VTS`로 기록되거나 장부 잔고가 변경되지 않도록 수정
- [x] **PBO 과최적화 확률 개선**: 유전 진화를 고정 격자 탐색으로 교체 (평균 PBO 67% → 18%, 한도 20% 유지) → 결과: DECISIONS #14
- [x] **`SOXL` OOS 200일선 열위 및 영국 ETP 시가 품질 분석**: `SOXL` 열위 원인 규명, 야후 `QQQ5.L`·`SMH3.L` 거래량 0(시가=종가) 바 영향 검토 → 결과: DECISIONS #13
- [x] **엔진·스냅샷 경량화 및 PBO 필드 추가**: 스냅샷 2.4MB → 0.97MB, PBO 필드 추가, 유전 진화 코드 제거로 GA 캐싱은 불필요해짐
- [ ] **63거래일 실시간 포워드 원장 검증**: `signal_ledger.jsonl` 무백필 `t+1` 시가 체결 성과 누적 점검

### Track B — Antigravity 주도 (대시보드·스펙·운영)
- [x] **KIS 예약 실행 시각 조정** (`.github/workflows/kis_paper_trader.yml`): `10:15`·`12:15`·`15:15`·`17:15 UTC` 4슬롯으로 지연 대응 및 `inputs.portfolio` 수정
- [x] **연구실 탭 문구 교정 & PBO/200일선 관문 UI 표시** (`index.html`, `assets/app.js`): 과거 승격 이력 아카이브 표기 및 `search_pbo`/`max_pbo`/`beats_sma200` 렌더링 완료
- [x] **대시보드 영국 ETP 2025+ 실시가 안내 반영** (DECISIONS #13): 종목 스튜디오(`QQQ5.L`·`SMH3.L`), 포트폴리오 탭, 감사 체크리스트에 2024년 이전 거래량 0 봉 주의 문구 표시
- [x] **고정 격자 탐색 문구 반영** (DECISIONS #14): 진화 탭 세대 그래프 빈 상태 처리(구 아카이브 구분), 유전 진화·UCB1 문구를 27조합 고정 격자 탐색으로 전환, 감사 체크리스트에 200일선·PBO ≤ 20% 추가
- [ ] **워크플로우·운영 모니터링**: 일간 신호 발행 및 KIS 모의투자 실행 시각 점검 (정시 체결 필요 시 외부 스케줄러 검토)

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
