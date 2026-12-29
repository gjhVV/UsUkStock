# AGENTS.md — UsUkStock (Antigravity × Claude Code)

## Collaboration Model
- **Antigravity**: 시스템 아키텍처 설계, GitHub Pages 대시보드(`index.html`, `assets/`), 협업·스펙 문서 정리, 통합 PR 검수·머지 및 GitHub Actions 워크플로우 운영
- **Claude Code**: 백엔드 퀀트 엔진(`src/usuk_quant/`), 백테스트·실행 엄밀성 검증, 브로커·거래소 달력 연동, 단위/계약 테스트(`tests/`) 작성 및 독립 코드 리뷰
- 공통 원칙: 착수 전 [`docs/COLLAB_TASKS.md`](docs/COLLAB_TASKS.md)와 `gh pr list`를 확인해 파일 충돌과 중복 작업을 방지한다.

## Engineering Discipline (`agent-skills` × `ponytail` × `superpowers` × `mattpocock` × `deepseek-harness`)
1. **Lifecycle**: `DEFINE` (스펙·`docs/DECISIONS.md` 확인) → `PLAN` (수정 범위 최소화) → `BUILD` (가장 작은 완전한 변경) → `VERIFY` (`py_compile` + `pytest -v`) → `SHIP` (PR).
2. **Smallest Complete Change (`ponytail`)**:
   - 요청되지 않은 추상화·래퍼·옵션·보일러플레이트 금지. 삭제가 추가보다 낫다.
   - 사소하지 않은 새 로직(분기·루프·백테스트·경계 검증)은 반드시 최소 1개의 단위/계약 테스트를 남긴다.
3. **Systematic Debugging & Verification (`superpowers`)**:
   - 버그 수정 시 추측 패치 금지 — 근본 원인을 먼저 재현·규명한다.
   - **"대충 맞을 것" 금지**: 현재 턴에서 실제 명령(`py_compile`, `pytest -v`)을 실행해 exit code 0을 확인하기 전에는 완료를 선언하지 않는다.
4. **Decision Memory (`mattpocock/skills` × `deepseek-harness`)**:
   - 전략·아키텍처 변경 전 [`docs/DECISIONS.md`](docs/DECISIONS.md)의 `Rejected` 목록을 먼저 확인해 이미 실패한 실험을 반복하지 않는다.

## Workflow Rules
- `main` 브랜치에 직접 push하지 말고 반드시 PR 브랜치를 만들어 올릴 것:
  - Antigravity: `feat/antigravity-<작업명>`, `fix/antigravity-<작업명>`, `chore/antigravity-<작업명>`
  - Claude Code: `claude/<세션명>` 또는 `feat/claude-<작업명>`, `fix/claude-<작업명>`
- 작업 시작 전 `git fetch origin`으로 최신 `origin/main`을 동기화하고, `gh pr list`로 상대 에이전트가 수정 중인 파일과 겹치지 않는지 확인할 것
- 한 에이전트가 작업 중인 브랜치/폴더를 다른 에이전트가 동시에 수정하지 말 것
- 코드·문서 PR에는 불가피한 경우가 아니면 자동 생성 데이터(`data/dashboard_snapshot.json`, `data/champions.json`, `data/*.jsonl`)를 포함하지 말 것 (일간 워크플로우가 갱신)
- PR 본문은 `.github/pull_request_template.md` 양식에 맞춰 3~5줄로 간결하게 작성할 것
- 임시 파일, 캐시(`data/cache/`, `__pycache__/`, `.pytest_cache/`, `*.log`)는 절대 커밋하지 말 것

## Strict Quant Invariants (절대 준수)
1. **Zero-Leakage & T+1 Execution**: 시그널 `w[t]`는 반드시 종가 `<= t` 데이터만 사용하고, `t+1` **시가**에 체결할 것(`next_open_returns`). `t` 종가 체결 금지 — 밤사이 갭은 직전 비중 `w[t-1]`이 부담.
2. **UK LSE Timezone Lag**: 영국 런던장(`QQQ5.L`, `SOXL.L`, `SMH3.L`) 실거래 바(`is_synthetic == False`)에는 당일 미국 종가가 아닌 **직전 미국 종가(`allow_exact_matches=False`)**만 사용할 것.
3. **Runtime Boundary & Snapshot Contract**: `data/dashboard_snapshot.json`은 저장 직전 `validate_snapshot_invariants()`를 통과해야 하며(`schema_version: "1.0.0"`, 유한수·비중 범위). `alpha_cagr_pct`는 음수여도 그대로 발행할 것, `pytest -v`가 항상 통과해야 함.

## Verification Commands
```bash
python -m py_compile $(git ls-files '*.py')
pytest -v
```
