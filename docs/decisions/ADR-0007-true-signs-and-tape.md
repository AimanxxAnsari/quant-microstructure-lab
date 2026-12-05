# ADR-0007: true trade signs, a cached tape, and spreads

- **Date:** 2026-12-01
- **Status:** accepted

## Context
Step H2.1, the first microstructure statistics, on the Nasdaq ITCH day (AAPL and MSFT, 30 July
2019). Classifying trades as buyer- or seller-initiated is a staple of the literature, usually
without the truth to check against.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Truth | The aggressor from the resting order an execution names (chosen) | Exact for visible executions | Hidden-order trades (`P`) have no usable side and are left out |
| Ordering | A message sequence number on every quote and trade (chosen) | "The quote before a trade" is exact even when many messages share a nanosecond | None |
| Ordering | Timestamps only | Simple | Ties within a nanosecond are ambiguous |
| Storage | Extract quotes (top of book on change) and trades once to Parquet under `data/` (chosen) | Statistics run in seconds instead of a 2.5-minute scan | A cache to keep in step with the parser |
| Trades | One trade per execution (chosen) | Matches the feed | A sweep counts several times and shares one mid path (stated; standard errors understated) |
| Lags | Re-run the classification with quotes lagged by 0.1 ms to 1 s (chosen) | Shows why older, second-stamped data got 79 to 85% | None |

## Decision
`itch.Tape` (on the order book), `tape.py` (`extract`, `load`), `signs.py` (tick, quote and
Lee-Ready rules, accuracy, quoted, effective, realised and impact spreads),
`studies/signs_study.py`, `make signs`.

## Consequences
- Lee-Ready is right on 99.1% (AAPL) and 98.0% (MSFT) of trades with exact quotes, 79.8% and
  81.1% with quotes lagged by a second; the tick rule 82.9% and 76.2%.
- Realised spreads are negative at short horizons for both stocks on this day (impact above
  the effective spread).
