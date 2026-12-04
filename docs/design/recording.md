# Recording

`make record` (or `uv run python -m quant_micro.recorder --hours H --root data/raw`) records
until stopped (Ctrl-C) or for H hours.

## What is stored (`storage.py`)
- Rows `(recv_ns, venue, channel, payload)`: local receive time in UTC nanoseconds, the venue,
  a channel tag (`book`, `trade`, `depth`, `control`, `snapshot:<SYMBOL>`) and the message text
  exactly as received.
- zstd Parquet, one file per venue every 10 minutes:
  `data/raw/<venue>/<YYYY-MM-DD>/<HH>/<HHMMSS>-<n>.parquet`. `read_raw(paths)` returns the rows
  in receive-time order.
- `data/raw/events-<YYYY-MM-DD>.jsonl`: one line per connect, disconnect (with seconds since
  the last message), gap, checksum mismatch, resync (`synced`, `stale`) and snapshot check
  (levels compared and mismatched).

## While recording (`recorder.py`)
- Kraken: `book` (depth 25) and `trade` for BTC/USD and ETH/USD; every book message is
  checksum-verified, and a mismatch reopens the connection for a fresh snapshot.
- Binance: `@depth@100ms` and `@trade` for BTCUSDT and ETHUSDT; books synced by
  `binance.Tracker` from REST snapshots (recorded) and compared with a fresh snapshot every 10
  minutes; a gap is logged and the book resynced.
- A connection silent for 60 seconds counts as dropped; reconnects back off up to 60 seconds.
  Nothing is ever filled in: a hole in the data stays a hole, and it is in the event log.
- Size: about 1 GB a day for the four books and trades.

## Data quality (`quality.py`, `make quality`)
- Reads the raw files back one at a time (memory stays flat) and checks everything again
  offline: Kraken book messages replayed and checksum-verified; Binance depth events replayed
  from the recorded snapshots, split into sessions at the recorder's connect events; trade ids
  checked for skips (inside a session, or across a break); silences over 5 seconds labelled
  by the event log (restart, disconnect, unexplained).
- Delay = local receive time minus the exchange's timestamp, signed, 1 ms bins, corrected by
  the recorder's clock readings (`sntp` against time.apple.com every 10 minutes; positive
  offset: the local clock is behind). In testing the Mac was 93 ms behind, which made 92% of
  Kraken's raw delays negative; delays before the first reading are reported as uncorrected.
- The recorder also logs `start` and `stop`, so a deliberate restart is not mistaken for a
  dropout. ADR-0006.
- Rows are replayed in the order they were written, never sorted by receive time: that is the
  wall clock, which stepped backwards 71 times (by up to 81 ms) in the first long recording,
  and sorting reordered Kraken updates enough to fail checksums (issue #5).
- Trade-id breaks come from the logged connects for both venues; a Kraken book snapshot marks
  a break only when there is no event log (issue #7). All 25 Kraken trade-id gaps in the first
  long recording fell within 9 s of a reconnect.
- A silence that overlaps the other venue's silences for more than half its length is labelled
  "both venues": a local network or machine cause, whatever each socket logged.
- `--until` (UTC; `make quality UNTIL=...`) fixes the end of the window. Without it, each venue's
  file list is taken when its replay starts, so a long run on a live recording can cover
  different windows for the two venues.
- Sleep: a sleeping Mac freezes the recorder; its sockets die unnoticed and it reconnects in
  brief wake-ups. The replay then finds gaps, which the recorder had already caught and
  resynced. Record on mains power with the lid open, or end the window before the sleep.
