# ADR-0010: price impact of market orders

- **Date:** 2026-12-05
- **Status:** accepted

## Context
Step H2.4: how far market orders move the price on the Nasdaq ITCH day, in trade time: the
response function, the memory of order signs, and impact against order size.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Unit | Market orders: executions with one timestamp and side merged (chosen) | One sweep is one decision; fixes the H2.1 caveat that a sweep counted several times | Two separate orders in the same nanosecond on the same side would merge (rare) |
| Response | Covariance, E[eps dm] - E[eps] E[dm] (chosen) | A day's drift with more buys than sells does not leak in | Differs slightly from the raw mean used in some papers |
| Errors | std(eps dm) sqrt(l / N), about N / l independent windows (chosen) | Honest about overlap at long lags | Approximate |
| Lags | Response to l = 300; gamma fitted over lags 1 to 50 (chosen) | Where the signal sits above the noise for one day | Range chosen after looking at the noise floor (stated) |
| Size | One-order response in ten volume buckets, log-log slope psi (chosen) | Single-order concavity is testable on anonymous data | Says nothing about metaorders: the square-root law is not tested |

## Decision
`impact.py` (`merge`, `orders`, `response`, `sign_acf`, `by_size`, `power_fit`),
`studies/impact_study.py`, `make impact`.

## Consequences
- AAPL: 49,168 executions are 29,379 orders; MSFT 26,917 and 15,444.
- R(1) = 0.48 and 0.46 ticks, growing to about 0.9 and 1.0 by 26 orders; beyond that one day
  cannot tell whether impact decays.
- gamma = 0.83 +- 0.03 (AAPL) and 0.78 +- 0.06 (MSFT); psi = 0.20 +- 0.02 and 0.14 +- 0.03.
