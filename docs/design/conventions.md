# Conventions

- **Time.** Every record keeps two timestamps: the exchange's event time (as the exchange gives
  it) and the local receive time, both in UTC, integer nanoseconds since the Unix epoch. The
  difference is the observed latency plus clock skew; neither is corrected silently.
- **Prices and sizes.** Parsed from the exchange's strings as `Decimal`, never `float`, so
  checksums and level matching are exact. Converted to floats only for statistics.
- **Books.** Price level to size; a size of zero deletes the level. Bids are kept highest
  first, asks lowest first.
- **Gaps.** A missing update raises `SequenceGapError` and a checksum disagreement raises
  `ChecksumMismatchError`. Recorders log the gap with both timestamps and resynchronise from a
  fresh snapshot; they never interpolate or fill.
- **Data.** Recorded and downloaded data live under `data/` (git-ignored) and are never
  committed; studies state their data window and reproduce from a reader's own recordings.
- **Sessions.** A tape is split into sessions at every feed break (Kraken: every snapshot);
  no return, OFI sum, lag or transition is computed across one. Kraken tapes use Kraken's
  exchange timestamps in arrival order, made non-decreasing; ITCH tapes use ns since midnight.
