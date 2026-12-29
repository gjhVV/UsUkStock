@AGENTS.md

## Claude Code Quick-Start Checklist
- **Role Split**: Claude Code owns backend quant engine (`src/usuk_quant/`), execution/backtest rigor, broker/calendar integration, unit/contract tests (`tests/`), and independent code review. Antigravity owns system architecture, dashboard UI (`index.html`, `assets/`), collaboration/spec docs, PR integration/merge, and GitHub Actions workflows.
- **Before Starting Work**:
  1. Run `git fetch origin` and sync against latest `origin/main` before branching (`claude/<session>` or `feat/claude-<task>` / `fix/claude-<task>`).
  2. Run `gh pr list` (and check [`docs/COLLAB_TASKS.md`](docs/COLLAB_TASKS.md)) so you do not edit files touched by an open Antigravity PR.
  3. Read [`docs/DECISIONS.md`](docs/DECISIONS.md) — especially **Implemented (#8–#11)** and **Rejected** — before changing strategy or backtest rules.
- **PR Hygiene & Shared Guardrails**:
  - Do NOT mix auto-generated data (`data/dashboard_snapshot.json`, `data/champions.json`, `data/*.jsonl`) into code or doc PRs unless strictly required; the daily workflow refreshes them.
  - Keep `t+1` **next-open** execution (`next_open_returns`), UK LSE `allow_exact_matches=False`, and negative `alpha_cagr_pct` publishing intact.
  - Never raise `promotion_max_pbo` (`0.20`) to fit results, never re-enable scheduled auto-promotion, never hand-edit `data/champions.json`, and never choose parameters from OOS metrics.
  - Fill `.github/pull_request_template.md` checking `[x] Claude Code` and verify `py_compile` + `pytest -v` pass before opening the PR.
