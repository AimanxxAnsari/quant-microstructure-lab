# ADR-0009: the microprice

- **Date:** 2026-12-04
- **Status:** accepted

## Context
Step H2.3: Stoikov's (2018) microprice, the mid plus the expected total move of the mid given
the spread and the imbalance at the best quotes, on the Nasdaq ITCH day, against the weighted
mid.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Sampling | Every change of the best quotes, next state = next change (chosen) | The paper's event time; no arbitrary clock step | Busy periods weigh more |
| States | 10 imbalance buckets, spreads of 1 and 2 ticks (chosen) | The paper's design; covers 95% (AAPL) and 99% (MSFT) of states | Wider spreads and moves over one tick are dropped (share reported) |
| Estimate | Symmetrised counts, g* = sum of B^k G1, iterated to 1e-12 (chosen) | Exact for the fitted chain; symmetry makes the sum converge | A chain that never mixes is refused rather than truncated |
| Evaluation | Fit on one half of market hours, score on the other, both ways (chosen) | Out of sample within one day | Two folds only; overlapping samples, so no standard errors |
| Score | Share of the realised mid change explained, 1 - MSE / mean square (chosen) | The mid itself scores 0, so gains read directly | Small numbers at long horizons |

## Decision
`microprice.py` (`states`, `fit_transitions`, `fit`, `Fit.adjustment`, `future_mid`,
`next_change`, `r2`), `studies/microprice_study.py`, `make microprice`.

## Consequences
- For the mid's next move the microprice beats the weighted mid in all four folds (AAPL +1.1%
  against -17.3%, MSFT +14.2% against +10.2%).
- At two ticks the weighted mid adjusts up to 0.90 ticks in the top bucket, the microprice
  0.46 (AAPL) and 0.31 (MSFT): the weighted mid overreacts when the spread is wide.
- At clock horizons the microprice leads for AAPL; for MSFT only at 0.1 s. Little is left at
  10 s and nothing at 60 s.
