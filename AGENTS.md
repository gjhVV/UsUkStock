# AGENTS.md — UsUkStock (Antigravity × Codex × Ponytail × Agent-Skills)

## Collaboration Model
- **Antigravity**: 시스템 아키텍처 설계, GitHub Pages 대시보드(`index.html`, `assets/`), 스펙 정리, 통합 PR 검수 및 워크플로우 운영
- **Codex**: 백엔드 퀀트 엔진(`src/usuk_quant/`), 신규 전략/헷지 실험, 알림·브로커 연동, 단위/계약 테스트(`tests/`) 작성 및 독립 코드 리뷰

## Engineering Discipline (from `addyosmani/agent-skills` & `DietrichGebert/ponytail`)
1. **Lifecycle**: `DEFINE` (스펙/계약 확인) → `PLAN` (수정 범위 최소화) → `BUILD` (가장 작은 완전한 변경) → `VERIFY` (`py_compile` + `pytest -v`) → `SHIP` (PR).
2. **Smallest Complete Change (Ponytail)**:
   - 요청되지 않은 추상화·래퍼·옵션·보일러플레이트 금지. 삭제가 추가보다 낫다.
   - 사소하지 않은 새 로직(분기·루프·백테스트·머니 로직)은 반드시 최소 1개의 단위/계약 테스트를 남긴다.
3. **Anti-Rationalization**: "대충 맞을 것", "테스트는 나중에" 금지. 변경 후 실제 명령 실행 결과로만 완료를 선언한다.

## Workflow Rules
- `main` 브랜치에 직접 push하지 말고 반드시 `feat/codex-<작업명>` 또는 `fix/codex-<작업명>` 브랜치를 만들어 PR로 올릴 것
- 한 에이전트가 작업 중인 브랜치/폴더를 다른 에이전트가 동시에 수정하지 말 것
- PR 본문은 `.github/pull_request_template.md` 양식에 맞춰 3~5줄로 간결하게 작성할 것
- 임시 파일, 캐시(`data/cache/`, `__pycache__/`, `.pytest_cache/`, `*.log`)는 절대 커밋하지 말 것

## Strict Quant Invariants (절대 준수)
1. **Zero-Leakage & T+1 Execution**: 시그널 `w[t]`는 반드시 종가 `<= t` 데이터만 사용하고, 수익률은 `t+1`에 적용할 것.
2. **UK LSE Timezone Lag**: 영국 런던장(`QQQ5.L`, `SOXL.L`, `SMH3.L`) 실거래 바(`is_synthetic == False`)에는 당일 미국 종가가 아닌 **직전 미국 종가(`allow_exact_matches=False`)**만 사용할 것.
3. **Snapshot Contract**: `data/dashboard_snapshot.json` 스키마(`schema_version: "1.0.0"`) 및 `alpha_cagr_pct > 0` 계약 테스트를 항상 유지할 것.

## Verification Commands
```bash
python -m py_compile $(git ls-files '*.py')
pytest -v
```
