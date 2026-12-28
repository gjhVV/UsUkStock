# SOXL.L volatility ablation

- Run date: 2026-12-27 UTC
- Script: `scripts/ablation_uk_alpha.py`
- Full report: `2026-12-27-soxl-volatility-ablation.json`
- Data window: SOXL.L live bars from 2024-04-08; 70% selection / 30% untouched OOS.
- OOS: 207 trading bars, 2026-03-03 through 2026-12-24.
- Champion registry: SOXL.L version 1 → version 2, `vol_target_ann` 28 → 20.

## Result

The predeclared grid selected `vol_target_ann=20` on the first 70% of SOXL.L live
bars. The candidate beat the incumbent in the held-out tail:

| Metric | SOXL.L incumbent | SOXL.L candidate | UK actual portfolio incumbent | UK actual portfolio candidate |
| --- | ---: | ---: | ---: | ---: |
| CAGR | 78.41% | 113.48% | 44.06% | 47.46% |
| Calmar | 1.201 | 2.214 | 0.575 | 0.630 |
| Max drawdown | -65.28% | -51.26% | -76.60% | -75.39% |

The predeclared promotion gate passed: both asset and portfolio OOS CAGR and
Calmar improved, and candidate SOXL.L `alpha_cagr_pct` was positive (187.04%).
The candidate was promoted to champion version 2 and recorded in
`data/evolution_history.jsonl`. The report's `champion_registry_modified=false`
records that the ablation runner itself was isolated; promotion was applied only
after the report passed its gate.

## Interpretation and next hypothesis

This supports the narrower claim that a 20% annualized underlying volatility
target improved the tested SOXL.L and UK portfolio tail from March to December
2026. The holdout is only 0.82 years and the selected grid was tested on one
asset; the result does not establish that 20% is a durable setting across market
regimes or other ETPs.

Next hypothesis: **the SOXL.L improvement persists on fresh out-of-time data
without further retuning**. Keep version 2 fixed and compare it with the recorded
version 1 baseline on the next untouched live window. Track asset and portfolio
CAGR, Calmar, drawdown, turnover, and cost drag. Revert only if the agreed
guardrail is breached; do not widen the grid based on this same holdout.

## Reproduction

The [fixed-window replay](2026-12-28-research-validation.md) preserves the
original controls and corrects the trade counts and portfolio cost summary.
The JSON above is the original historical record.

```bash
python scripts/ablation_uk_alpha.py --mode replay --output /tmp/uk_alpha_ablation.json
```
