# ADR-0016: short-horizon prediction of the mid

- **Date:** 2026-12-08
- **Status:** accepted

## Context
Step H3.1 and H3.2: whether the H2 statistics predict the mid's next move, on the ITCH day and
the Kraken window. Kolm, Turiel and Westray (2023) find order-flow imbalance features beat raw
book states, with an effective horizon of about two price changes; Gould and Bonart (2015)
find queue imbalance predicts the next mid move, most for large-tick stocks; Briola,
Bartolucci and Aste (2025) warn that strong forecasts often are not tradable signals.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Sampling | A 100 ms clock grid inside each span (chosen) | Fixed horizons in time; the latency test needs clock time | Quiet periods weigh as much as busy ones |
| Sampling | Event time (every book change) | Closer to Kolm et al. | Horizons in events do not map to latency in ms |
| Features | H2's statistics: spread, imbalance, OFI, signed flow, past move over 1 and 10 s, deeper-level OFI on Kraken (chosen) | Interpretable, tied to H2 | Hand-picked; a learned representation might find more |
| Models | Least squares and logistic regression, LightGBM as a check (chosen) | Linear baselines plus a nonlinear check; reproducible | No deep model (thin data: one day, 68 hours) |
| Validation | Expanding walk-forward blocks with purged training targets (chosen) | No look-ahead, no overlap of training targets with test time | Few blocks; no confidence intervals |
| Validation | Shuffled cross-validation | More folds | Leaks the future through overlapping targets |
| Score | R-squared against no move, hit rate on rows with a move (chosen) | Zero means no better than doing nothing | Hit rates ignore how big the moves are; the trading test covers that |

## Decision
`features.py` (`grid`, `panel`), `predict.py` (`folds`, `standardise`, `ols`, `logistic_fit`,
`logit`, `gbm`, `score`, `walk_forward`), `studies/prediction_study.py`, `make predict`.
LightGBM added as a dependency (pinned in `uv.lock`).

## Consequences
- Results are in the README's H3 section.
- The trading test (H3.3) reuses the cached out-of-sample predictions.
