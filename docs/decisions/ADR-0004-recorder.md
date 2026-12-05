# ADR-0004: the live recorder

- **Date:** 2026-12-01
- **Status:** accepted; amended by [ADR-0013](ADR-0013-kraken-only.md): the recorder records Kraken only

## Context
Step H1.4: days of Kraken and Binance books and trades for H2's statistics, recorded so that
every book can be rebuilt and checked again later, with every interruption visible.

## Options considered
| Topic | Option | For | Against |
|---|---|---|---|
| What to store | Every raw message as received, with local receive time, plus Binance's REST snapshots (chosen) | Books, features and checks can be replayed and rerun; nothing is lost to a bug in derived data | Larger than storing book states (about 1 GB a day here) |
| What to store | Top-of-book or book states only | Small | Cannot be rechecked; a book bug would be baked in |
| Files | zstd Parquet per venue, one file every 10 minutes, foldered by date and hour (chosen) | A crash loses at most 10 minutes; columnar and compact | Many small files (fine at this scale) |
| Verification | Kraken checksum on every book message; Binance synced and compared with a fresh snapshot every 10 minutes (chosen) | Problems found while recording, not weeks later | Some CPU |
| Failures | Log every connect, disconnect (with seconds since the last message), gap, checksum mismatch, resync and check to a JSON-lines event log; reconnect with backoff (chosen) | Every hole in the data is on record; nothing is filled | Holes remain holes |
| Kraken mismatch | Reopen the connection (Kraken sends a fresh snapshot on subscribe) (chosen) | Simple and certain | A second or so of data around the resync |
| Testability | Connection and snapshot fetch injected (chosen) | Offline tests with scripted sockets, forced disconnects and bad checksums | None |
| Binance logic | One I/O-free `Tracker` shared by the recorder and the live check script (chosen) | One tested copy of the sync and snapshot-check logic | None |

## Decision
`storage.py` (`ParquetSink`, `EventLog`, `read_raw`), `recorder.py` (`Recorder`, `main`),
`binance.Tracker`; `make record`.

## Consequences
- Offline tests: a dropped Kraken connection is logged and reconnected with nothing filled; a
  bad checksum forces a resync; a Binance gap is logged and resynced; the Tracker's snapshot
  check compares untouched levels; the sink writes per venue and reads back in time order.
- A 3-minute live run (2026-12-01) recorded 81,311 messages (68,469 Kraken book updates, about
  390 a second at depth 25) in 2.1 MB: about 1 GB a day.
