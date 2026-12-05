# ADR-0006: checking the recording's quality, and the local clock

- **Date:** 2026-12-01
- **Status:** accepted; amended by [ADR-0013](ADR-0013-kraken-only.md): the quality study covers Kraken only

## Context
Step H1.6: before H2 uses the recordings, measure how complete and how correct they are, and
how long data take to arrive.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Verification | Re-check offline from the raw messages: replay both books, re-verify Kraken's checksums, check trade ids (chosen) | Independent of the recorder's own verdicts | Replaying days of Kraken messages takes minutes |
| Verification | Trust the recorder's event log | Fast | A recorder bug would hide itself |
| Delay | Correct by NTP offsets logged by the recorder every 10 minutes (chosen) | The local clock drifts; a single reading at analysis time is not the offset during recording | Needs `sntp` (macOS); elsewhere delays are reported uncorrected |
| Delay | Raw delays | Simple | The test Mac was 93 ms behind: 92% of Kraken's raw delays were negative |
| Restarts | Log `start` and `stop` (chosen) | A deliberate restart is not a dropout | Older recordings infer restarts from a new connect without a disconnect |
| Histogram | Signed, 1 ms bins from -1 s to +10 s, with counts below and above (chosen) | Exact percentiles to 1 ms with flat memory | Values beyond the range are only counted |

## Decision
`quality.py` (`Coverage`, `Clock`, `Delays`, `TradeIds`, `kraken_quality`,
`binance_quality`, `silences_by_cause`, `event_summary`), `studies/quality_study.py`,
`make quality`; recorder logs `start`, `stop` and `clock`.

## Consequences
- The README's data-quality section is filled from the reader's own recording and changes
  with each one; it states its window.
- A 4-minute test re-verified 51,122 Kraken messages (0 mismatched), with no missing trades.
