# ADR-0014: the H2 studies on the Kraken recording

- **Date:** 2026-12-07
- **Status:** accepted

## Context
The six H2 studies (ADR-0007 to ADR-0012) ran on one Nasdaq ITCH day. The 68-hour Kraken
recording (BTC/USD and ETH/USD, book depth 25 and trades, every checksum verified) is the
second dataset. It differs from ITCH in four ways that matter: it has breaks (reconnects and
a 2.1-hour network outage), the market never closes, the ticks are tiny against the price
(BTC/USD 0.1, about 0.017 bps), and every trade carries the taker's side.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Storage | A cached tape per pair, built once from the raw rows (chosen) | The studies run in seconds instead of an hour of replay | A second cache to keep in step with the recorder's format |
| Order | Raw rows in written (arrival) order (chosen) | The order the book was built in; the wall clock steps back | Ties between channels follow the network, not the exchange |
| Order | Sort by receive time | Simple | Reorders book updates when the clock steps back (rejected, as in the quality study) |
| Time | Kraken's own timestamps, made non-decreasing per pair (chosen) | One exchange clock for books and trades; the local clock's offset does not enter | 28,769 BTC repairs, the largest 0.01 ms (stated) |
| Time | Local receive time corrected by the logged NTP offsets | Covers snapshots, which carry no time | Offsets are read every 10 minutes and jitter by tens of ms |
| Sessions | A new session at every book snapshot; untrusted from a book subscribe or a checksum mismatch until then (chosen) | Follows the stream itself, in arrival order, so a clock step cannot misplace a break | Trades in that gap are dropped (1 for BTC; counted) |
| Sessions | Breaks at the logged connect events | Uses the event log directly | Event times are wall-clock; a step back could put a break after the snapshot |
| Studies | One code path: ITCH is one session spanning market hours (chosen) | The same code for both sources; the ITCH results reproduce byte for byte | Every module had to learn about sessions |
| Prevailing quote | By arrival order (chosen) | Kraken sends each trade just before the book update it causes (98% share its timestamp) | Relies on that order holding |
| Volatility | RV summed over sessions with the time covered, scaled to a 24-hour day; correlations over the time both books were live (chosen) | No return spans a break | Sessions shorter than two steps drop out at long intervals |
| Seasonality | Hour of the UTC day, pooling the days, per hour of data covered (chosen) | A 24-hour market has no open or close | Each hour is seen two or three times |
| Microprice | The paper's state space, unchanged, with a measured diagnostic (chosen) | Comparable with the ITCH run; the diagnostic shows where it fails | Almost every crypto mid move leaves the state space, so it is not a fair test there |

## Decision
`kraken_tape.py` (`replay`, `build`, `load`), sessions and spans in `tape.TapeData`, session
handling in `signs`, `ofi`, `microprice`, `impact`, `volatility.pieces` / `rv_pieces` and
`seasonality.hourly`; `microprice.kept_by_move`; `studies/sources.py` and `--source kraken` on
every study; `make kraken-tape`, `make h2-kraken`.

## Consequences
- Results, with the comparison to the ITCH day, are in the README and `docs/projects/h2.md`.
- The microprice on crypto needs a different state space before it says anything; done in
  ADR-0015 (spread buckets in bps), with multi-level OFI.
- The OFI depth regression on Kraken uses Newey-West errors (4 lags over 132 windows), since
  neighbouring 30-minute windows move together; the ITCH result keeps its classical errors
  as published (13 windows are too few for a useful HAC estimate), with the HAC value in
  `reports/ofi.json`.
- The tape build's counts (checksums, dropped trades, timestamp repairs) are shown in the
  README, not only in the build's metadata.
