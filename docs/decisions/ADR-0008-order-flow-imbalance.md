# ADR-0008: order-flow imbalance

- **Date:** 2026-12-04
- **Status:** accepted

## Context
Step H2.2: Cont, Kukanov and Stoikov's (2014) result, mid-price changes linear in order-flow
imbalance at the best quotes with a slope that falls with depth, on the Nasdaq ITCH day.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Events | Every change of the top of book from the ITCH tape, `e_n` as in the paper (chosen) | Exact event sequence | One-sided books contribute nothing (rare in market hours) |
| Fits | One regression per 30-minute window, intervals of 1, 10 and 60 s (chosen) | The paper's design (10 s, half-hour windows); slopes vary with depth through the day | Only 13 windows in a day |
| Comparison | Trade imbalance with true signs (chosen) | Shows how much of price formation is quotes, not trades | None |
| Depth | Log window slope on log mean depth at the best quotes (chosen) | Tests the paper's slope proportional to 1 / depth | 13 points; classical standard errors |

## Decision
`ofi.py` (`contributions`, `intervals`, `ols`, `window_fits`), `studies/ofi_study.py`,
`make ofi`.

## Consequences
- At 10 s, OFI explains 77% (AAPL) and 84% (MSFT) of mid moves on average across windows;
  trade imbalance 30% and 36%.
- Log slope on log depth: -1.47 +- 0.29 (AAPL, consistent with -1) and -1.37 +- 0.13 (MSFT,
  3 standard errors steeper).
