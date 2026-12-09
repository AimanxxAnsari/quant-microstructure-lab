# ADR-0019: a queue-reactive simulator

- **Date:** 2026-12-09
- **Status:** accepted

## Context
Step H4.2: an order-flow simulator calibrated on our tapes, so strategies (and later the
execution of a large order) can be tested on more paths than one recorded day or week, and
checked against the data. Huang, Lehalle and Rosenbaum's queue-reactive model suits
large-tick books; Hawkes models capture the clustering and memory of order flow but are
harder to estimate on this little data.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Model | Queue-reactive, Model I: rates depend on the own queue's size (chosen) | Estimated directly from counts and times; checked against exact ITCH fills | No memory of order flow; only one-tick books |
| Model | Hawkes processes | Order-flow memory | Fragile estimation on one day and one week |
| Units | Average event size per symbol (chosen) | The paper's choice; one unit per event | Large orders become one unit |
| Data | Only one-tick stretches, from totals per price for both sources (chosen) | Same code for ITCH and Kraken | The four books spend 22% (MSFT) to 47% (AAPL) of the time at wider spreads, outside the model |
| Restart | After a depletion, theta and restart sizes from the data (chosen) | No arbitrary distribution | Restart sizes ignore the time of day |
| Checks | Mid moves per hour, reversals, sign autocorrelation, queue sizes, fill probability against the replay (chosen) | Tests what a strategy needs from a simulator | One seed |

## Decision
`qr.py` (`events`, `fit`, `simulate`, `fill_probability`), `studies/qr_study.py`, `make qr`;
the replay records each join's size ahead, spread and outcome (`passive.Fills`).

## Consequences
- Results, and where the model fails, are in the README's H4 section.
