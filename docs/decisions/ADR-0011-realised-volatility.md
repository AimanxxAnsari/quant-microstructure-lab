# ADR-0011: realised volatility, the signature plot and the Epps effect

- **Date:** 2026-12-05
- **Status:** accepted

## Context
Step H2.5: how volatility and correlation estimates depend on the sampling interval, on the
Nasdaq ITCH day (AAPL and MSFT).

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Prices | Log mid at every change and log trade price at every execution (chosen) | Shows both quote noise and bid-ask bounce | None |
| Sampling | Previous-tick grids from 0.01 s to 30 minutes, averaged over up to ten shifted grids (chosen) | Less sampling noise at every interval | Shifted grids are not independent |
| Noise-robust | Two-scale RV with slow scale n^(2/3) (chosen) | Simple, consistent under iid noise | Realised kernels are more efficient (not needed here: little noise) |
| Correlation | Grid correlation by interval against Hayashi-Yoshida over two-scale variances (chosen) | HY needs no common grid; two-scale variances avoid noise pulling it down | HY does not handle delayed reactions |
| Lead-lag | HY covariance with one clock shifted, -5 to 5 s (chosen) | Explains why HY sits below the 10 s grid correlation | Uneven shifts: described by its half-widths, not summed |

## Decision
`volatility.py` (`on_grid`, `realised_variance`, `returns_on_grid`, `tsrv`,
`hayashi_yoshida`, `hy_correlation`, `lead_lag`, `grid_correlation`),
`studies/volatility_study.py`, `make volatility`.

## Consequences
- No rise at fine sampling: mid and trade RV are flat from 1 s to 5 minutes within sampling
  error; every-change RV is 0.84 (AAPL) and 0.91 (MSFT) times two-scale RV, lower rather than
  higher (mid changes come in runs). Noise at most 0.2 to 0.3 bps.
- AAPL-MSFT correlation 0.11 at 0.01 s, 0.39 at 10 s; Hayashi-Yoshida 0.17, because the
  comovement is spread over about a second either side of zero.
