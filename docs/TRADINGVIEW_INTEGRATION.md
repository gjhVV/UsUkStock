# TradingView integration: core parity diagnostic

## What this adds

`tradingview/usuk_core_parity.pine` is a Pine Script chart diagnostic for the
Python strategy's causal underlying trend and annualized 20-session volatility
base layer. It shows the SMA distance and the trend-plus-volatility core weight
proxy and can alert on trend state changes after the daily bar closes.

This intentionally does not claim parity with `generate_artistic_weights()`.
The Python target weight also includes macro/VIX controls, Wavelet and squeeze
signals, dip/reversal rules, stops and cooldowns, ML probability, and rebalance
bands. Those path-dependent rules are not ported to Pine, so a plotted proxy must
never be interpreted as the live system's target allocation or a trade order.

## Setup

1. Open TradingView's Pine Editor and paste `tradingview/usuk_core_parity.pine`.
2. Add it to a **daily** chart. Pick the matching 1x underlying (`NASDAQ:QQQ` for
   QQQ-linked assets, `NASDAQ:SOXX` for SOXX-linked assets, or `NASDAQ:SMH` for
   SMH-linked assets). Set the SMA length, entry/exit buffers, volatility target,
   and scaling power from `assets.<asset_key>.live_signal.tradingview_core` in the
   latest dashboard snapshot. The daily pipeline includes that compact config
   with each live signal, along with the SMA 150/200/220 distances and vol20 for
   side-by-side observation.
3. On an LSE-listed asset chart, enable **LSE chart: use prior US session**. This
   uses the last completed US daily bar so the chart diagnostic follows the
   system's strict LSE session lag.
4. Create alerts from **Core trend entered** and **Core trend exited**. Use them
   for review only; they do not place orders and do not replace the Python signal.

## Validation and limits

The script uses daily confirmed bars and `lookahead_off` for same-session US
charts. Its prior-session LSE path offsets all three source values (close, SMA,
and volatility) by one completed US session. Chart-provider adjustments,
holidays, and data revisions can still create small differences from the
Python/Yahoo inputs. Compare the selected underlying, date, SMA distance, and
20-day volatility before treating a mismatch as a strategy issue.

The current cloud instance still has not published the Yahoo Finance allow rule,
so live end-to-end parity against fresh Python data has not been established.
This Pine diagnostic is an observability surface; any future strategy change
still needs the Python walk-forward/OOS experiment and promotion guardrails.
