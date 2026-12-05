# ADR-0003: Binance snapshot plus diff sync, and checking it

- **Date:** 2026-12-01
- **Status:** accepted; superseded by [ADR-0013](ADR-0013-kraken-only.md): Binance and this code were removed

## Context
Step H1.3: Binance sends no checksum. Its spot diff-depth stream (`@depth@100ms`) numbers
updates (`U` to `u` per event), and a REST snapshot carries `lastUpdateId`; Binance documents
how to join them. A book can pass every sequence check and still be wrong, so it needs a
second check against fresh snapshots.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| Sync | Binance's documented spot procedure: buffer, snapshot, drop `u <= L`, first event straddles `L + 1`, then `U <= id + 1` (chosen) | The exchange's own rule; every gap is detectable | A snapshot older than the buffer must be fetched again |
| Gap | Raise `SequenceGapError`, unsync, rebuild from a new snapshot (chosen) | Never patches a gap | Data lost until resynced (logged) |
| Check | Pause applying events while a fresh snapshot downloads, apply up to the event straddling its id, compare every level that event did not touch (chosen) | Exact: untouched levels must match to the digit | Only the snapshot's 1,000 levels per side |
| Check | Compare the live book with any snapshot | Simple | The snapshot's id usually falls inside an event, so legitimate differences look like errors |
| Window | Compare only inside the depth the sync snapshot reached, on both books (chosen) | A diff-built book never hears of deep levels that do not change | Deeper levels are unverified |

## Decision
`binance.py` (`parse_event`, `parse_snapshot`, `BinanceBook`, `compare`);
`scripts/binance_live_check.py`.

## Consequences
- Tests: the documented procedure, a snapshot too old, a first event that does not straddle,
  gaps and stale events, 200 random streams where any dropped event is caught, and the
  comparison window.
- Live check results: [removed: Binance-derived; ADR-0013]
