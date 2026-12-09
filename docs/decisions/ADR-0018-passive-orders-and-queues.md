# ADR-0018: passive orders replayed with queue position

- **Date:** 2026-12-08
- **Status:** accepted

## Context
Step H4.1. H3 showed a taker cannot pay the spread with short-horizon predictions. A passive
order earns the spread instead, but only if it fills, and the fills that come are the ones the
market sends against you (adverse selection). Whether a resting order fills depends on its
place in the queue. ITCH names every order, so that place is known exactly; Kraken publishes
only the total size at each price, so it must be modelled.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Truth | Exact FIFO queue from ITCH order events (chosen) | No model risk; lets the models be checked | One day, Nasdaq only |
| Models | Conservative and probabilistic as a bracket (chosen) | Bounds the answer where the queue is unknown; hftbacktest's defaults | Two numbers instead of one |
| Strategy | Join the best on both sides; rejoin at the back when a better price appears; an order left alone at its price stays (chosen, corrected 2026-12-09) | Defined the same way for every model; keeps the fills that come when a level is wiped out | None found |
| Strategy | Rejoin on every change of the best (first version, rejected) | Simple | Misses the fills of an order left alone at its price, the worst ones: made the strategy look better than it is |
| Signal | The H3 out-of-sample prediction skips the side it expects to be picked off (chosen) | Tests whether a signal useless to a taker helps a maker | Thresholds compared after the fact |
| Our impact | Ignored: orders of negligible size (chosen) | The recorded book stays valid | Larger orders would change the queue and the price |
| Measure | Markouts at 1, 10 and 60 s against the half-spread earned (chosen) | Separates spread earned from adverse selection; no inventory path assumptions | Not a full profit and loss with inventory financing |

## Decision
`itch.Tape.orders` and `tape.load_orders`; `passive.py` (`Exact`, `Conservative`,
`Probabilistic`, `Rules`, `simulate`, `markouts`); `studies/passive_study.py`, `make passive`.

## Consequences
- Results are in the README's H4 section.
- Correction (2026-12-09): the first published results came from the rejected rule. With the
  corrected one, fills are about three times as many and 1 s markouts 0.1 to 0.2 bps worse;
  the H3 signal's benefit is smaller, and the bracket still holds.
- The queue-reactive simulator (H4.2) can be checked against the same exact fills.
