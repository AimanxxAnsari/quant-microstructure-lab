# ADR-0012: intraday patterns

- **Date:** 2026-12-05
- **Status:** accepted

## Context
Step H2.6: how spreads, depth, volume and volatility change through the trading day, on the
Nasdaq ITCH day (AAPL and MSFT).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Buckets | 15 minutes, 26 per day (chosen) | Enough resolution to see the open and close | Each bucket is noisy on one day |
| Quotes | Time-weighted on a 1 s grid (chosen) | Each quote counts for how long it stood, across bucket edges | One-second resolution (fine at 15-minute buckets) |
| Volume | Continuous trading only (chosen) | The tape has no crosses; stated | Understates the close |
| Volatility | From 10 s mid returns (chosen) | Flat signature plot (H2.5), so little noise | None |
| Summary | First and last bucket against the median of the rest (chosen) | One number per end, robust to a single odd bucket | Ignores the shape in between (the chart shows it) |

## Decision
`seasonality.py` (`profile`, `shape`), `studies/seasonality_study.py`, `make seasonality`.
Market hours are rounded to the grid, because the exchange stamps the open and close a few
microseconds after the round time.

## Consequences
- Volume U-shaped (first bucket 2.8 to 4.0 times the typical one, last 5.0 to 6.5 times).
- Volatility 3.3 to 4.5 times at the open, 1.75 to 1.80 at the close.
- Spreads about twice their typical width at the open; depth 0.45 to 0.75 times at the open
  and 1.7 to 1.8 times at the close.
