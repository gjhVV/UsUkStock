"""Command-line interface for UsUkStock AI Quantitative Evolution System."""

from __future__ import annotations

import argparse
import sys

from usuk_quant.pipeline import run_full_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="usuk-quant",
        description="UsUkStock Self-Evolving AI Quantitative Backtest & Signal Engine (US & UK Leveraged ETFs)",
    )
    parser.add_argument(
        "--mode",
        choices=("evolve", "daily"),
        default="evolve",
        help="evolve: run the fixed-grid strategy search + Champion/Challenger guardrail; daily: score with active Champions",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass local Yahoo Finance disk cache and download fresh market data",
    )
    args = parser.parse_args(argv)

    snapshot = run_full_pipeline(
        evolve=(args.mode == "evolve"),
        force_refresh=args.force_refresh,
    )

    print(f"\n=== UsUkStock AI Evolution Complete ({snapshot['meta']['market_date']}) ===")
    print(f"{'Asset':10s} | {'Action':18s} | {'Wt':>5s} | {'Act CAGR':>9s} vs {'B&H':>8s} | {'Act MDD':>8s} vs {'B&H':>8s} | {'Ext CAGR':>9s} vs {'B&H':>8s} | {'OOS Verdict'}")
    print("-" * 124)
    for key in snapshot["meta"]["asset_order"]:
        a = snapshot["assets"][key]
        sig = a["live_signal"]
        am = a["actual_backtest"]["metrics"]
        em = a["extended_backtest"]["metrics"]
        ev = a["evolution"]
        print(
            f"{key:10s} | {sig['action_tag']:18s} | {sig['target_weight_pct']:4.0f}% | "
            f"{am['cagr_pct']:+8.1f}% vs {am['bh_cagr_pct']:+7.1f}% | "
            f"{am['mdd_pct']:7.1f}% vs {am['bh_mdd_pct']:7.1f}% | "
            f"{em['cagr_pct']:+8.1f}% vs {em['bh_cagr_pct']:+7.1f}% | "
            f"{ev['promotion_verdict']} (ML:{a['ml_report']['model_status']} AUC={a['ml_report']['oos_auc']:.3f})"
        )
    print("\n=== Multi-Asset Portfolios ===")
    for pk, p in snapshot["portfolios"].items():
        if not p:
            continue
        pm = p["metrics"]
        print(
            f"{pk:18s} | CAGR {pm['cagr_pct']:+6.1f}% vs B&H {pm['bh_cagr_pct']:+6.1f}% | "
            f"MDD {pm['mdd_pct']:6.1f}% vs B&H {pm['bh_mdd_pct']:6.1f}% | "
            f"Sharpe {pm['sharpe']:.2f} | Calmar {pm['calmar']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
