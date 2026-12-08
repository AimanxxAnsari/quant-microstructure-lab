# ADR-0015: a bps microprice and multi-level OFI for crypto books

- **Date:** 2026-12-07
- **Status:** accepted

## Context
On the Kraken books (ADR-0014) two H2 results failed for reasons in the method, not the
market. Stoikov's tick-based state space (spreads of one or two ticks, moves of at most one)
kept 1% of the transitions where the mid moved, so the microprice was fitted on almost no
moves. And OFI at the best price explained less than on the ITCH day, with a slope that did
not fall with depth, on books whose next level is often far from the best.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Microprice states | Spread in bps, quantile buckets; expected move straight from the data (chosen) | Keeps every move; works whatever the tick; equals the paper's fit when nothing is dropped | Buckets are chosen from the training half, so they shift with the regime |
| Microprice states | A wider tick state space (spreads to 10 ticks, moves of several ticks) | Closest to the paper | The state count grows fast and many states are thin on 68 hours |
| Microprice states | Keep the paper's version only | Comparable with ITCH | Not a test of the microprice on these books |
| OFI depth | Multi-level OFI over the best 1, 2, 5, 10 levels, equal weights, depth over the same levels (chosen) | Xu, Gould and Howison's measure; tests whether the missing explanation sits behind the best price | Equal weights are a choice (Cont, Cucuringu and Zhang use a principal component) |
| OFI depth | Depth within a band of bps around the mid | Same regression | Needs the same rebuild and answers less |
| Storage | Per-level contributions and depth in 1-second bins aligned to the OFI grid (chosen) | Small (one row per second of data); intervals are exact sums | Intervals must be whole seconds |
| Storage | Every level of every event | Any interval | Gigabytes per pair |

## Decision
`kraken_tape`: `LEVELS = 10`, level bins in `<PAIR>_levels.parquet`, `load_levels`.
`ofi.level_intervals`, `ofi.integrated`. `microprice.states_bps`, `spread_edges`, `fit_bps`.
The microprice and OFI studies report both versions for Kraken; ITCH is unchanged.

## Consequences
- Multi-level OFI: summing the best 10 levels raises the 10 s R-squared from 0.45 to 0.73
  (BTC) and 0.23 to 0.70 (ETH). With depth over the same levels the slope against depth is
  -0.98 +- 0.07 for ETH (the paper's -1) and -0.44 +- 0.11 for BTC, closest at 5 levels
  (-0.85 +- 0.13); at the best price alone it was about 0 for BTC and positive for ETH.
- bps microprice: it beats the weighted mid in 20 of 20 fold and target pairs, but its own
  gain over the mid is small (best +2.5% for BTC and +1.3% for ETH at 0.1 s); the weighted mid
  overshoots badly on wide spreads (-630% and -705% on the next move).
- Level 1 of the binned OFI equals the quote-based OFI on every interval of the recording (to
  1e-10); the other four studies reproduced byte for byte from the rebuilt tape.
- A tape built before this change has no level bins: rebuild it with
  `uv run python -m quant_micro.studies.sources --force`.
