# ADR-0020: executing a large order

- **Date:** 2026-12-09
- **Status:** accepted

## Context
Step H4.3: how to work a parent order over minutes, on the recorded books and in the
queue-reactive simulator (ADR-0019). Almgren and Chriss (2000) trade expected impact against
price risk; the replay can measure risk and the cost of crossing the spread, but our orders
cannot move a recorded book, so only the simulator can show our own impact.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Schedules | At once; Almgren-Chriss with kappa T = 0 (TWAP), 2, 5; passive TWAP (chosen) | Spans aggressive to passive; the closed form needs no fitted impact parameters | kappa T is a grid, not fitted to a risk aversion |
| Replay | Market children at the best price, passive children with the queue models (chosen) | Exact queue on ITCH; the same engine as H4.1 | No impact of our own; children assumed no larger than the best queue |
| Simulator | Our orders inside the queue-reactive chain (chosen) | Our orders empty queues and move the mid as the model says | Inherits the model's gaps: no order-flow memory, one-tick books only |
| Comparison | Paired with TWAP on the same parents or random stream (chosen) | Removes most of the market's noise from the comparison | Paths diverge once our orders act |
| Sizes | 1 and 5 units of the average event a slice in the simulator (chosen) | Small and large next to the queue | Larger orders would need deeper book levels than the model has |

## Decision
`execution.py` (`schedule`, `taker_cost`, `SliceEngine`, `passive_slices`,
`simulate_parent`), `studies/execution_study.py`, `make execution`; `passive.ReplayEngine` made
public so it can be extended; `qr.Chain` likewise.

## Consequences
- Results are in the README's H4 section; H4 is complete.
