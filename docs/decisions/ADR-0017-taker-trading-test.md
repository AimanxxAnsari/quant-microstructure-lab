# ADR-0017: the taker trading test after fees and latency

- **Date:** 2026-12-08
- **Status:** accepted

## Context
Step H3.3: whether the out-of-sample predictions of H3.2 pay after the spread, fees and
latency. Briola, Bartolucci and Aste (2025) show strong forecasts are often not tradable
signals; Kraken Pro's spot taker fee is 80 bps a side at the entry tier and 9 bps at the top
tier, while the moves predicted are a fraction of a bp to a few bps.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Execution | Taker: cross the spread on entry and exit (chosen) | Fills are certain, so the simulation is honest | Pays the spread twice |
| Execution | Passive (maker) orders | Earns the spread; Kraken's top-tier maker fee is 0 | Needs queue position and adverse selection; left for H4 |
| Overlap | One trade at a time (chosen) | Counts each move once; trade counts mean something | Fewer trades |
| Thresholds | Fixed in bps, 0 to 5, with at least 100 trades for a best (chosen) | Thresholds do not look at test data | The best is still chosen after the fact (stated as an optimistic bound) |
| Latency | A grid, 0 to 1000 ms, with Kraken's measured 27 ms and 231 ms marked (chosen) | Shows the decay; applies to both sources | Not this machine's exact delays |
| Result | Mid edge, gross after the spread, break-even fee per side (chosen) | Separates the prediction from the cost of acting on it | A fee schedule changes over time |

## Decision
`backtest.py` (`taker_trades`, `Trades`, `per_share_fee_bps`), `studies/trading_study.py`,
`make trade`; `make h3` runs prediction and trading.

## Consequences
- No combination with at least 100 trades makes money before fees on either source: every
  break-even fee is negative. The predictions are right on average (the mid moves their way)
  but by less than the spread.
- The next question is passive execution (H4), where the spread is earned rather than paid.
