# Order books

## L2 book (`book.py`)
- `L2Book`: per side, price to total size, both `Decimal`. `apply(side, price, size)` sets a
  level (size 0 deletes); `top(side, n)` returns bids high to low and asks low to high;
  `truncate(depth)` keeps the best levels; `crossed()` flags a best bid at or above the best
  ask. Non-Decimal or non-positive prices raise `DataInputError`.

## Kraken (`kraken.py`)
- `parse(raw)`: a v2 `book` snapshot or update as `BookMessage` (kind, symbol, bids, asks,
  checksum, exchange time in ns), or None for other messages. Numbers must come in as
  `Decimal`.
- `checksum(book)`: CRC32 over the top 10 asks (low to high) then bids (high to low), each
  price and size as fixed-point digits without the point or leading zeros.
- `KrakenBook`: applies a snapshot (clearing first) or an update, truncates to the subscribed
  depth, and compares checksums; a mismatch raises `ChecksumMismatchError` and unsyncs the
  book, and an update before a snapshot raises `DataInputError`.
- Checks: Kraken's worked example (3310070434); trailing zeros and exponent formatting;
  deletes and truncation; loud failures. Live: `scripts/kraken_live_check.py`. ADR-0002.

## Binance (`binance.py`)
- `parse_event`: a `depthUpdate` event (`U`, `u`, event time, changed levels; size 0 deletes)
  or None. `parse_snapshot`: the REST snapshot with `lastUpdateId`.
- `BinanceBook`: buffers events until `on_snapshot` (False if the snapshot is older than the
  buffer: fetch again), drops events the snapshot already holds, requires the first kept
  event to straddle the snapshot's id, then requires contiguous events; a jump raises
  `SequenceGapError` and unsyncs. It records how deep the sync snapshot reached
  (`bid_floor`, `ask_ceiling`).
- `compare`: against a fresh snapshot taken inside the book's last event, every level that
  event did not touch must match, within the window both books cover.
- Live: `scripts/binance_live_check.py` pauses applying events while a snapshot downloads, so
  the comparison is exact. ADR-0003.

## Nasdaq ITCH 5.0 (`itch.py`)
- `messages(stream)`: every message from a `NASDAQ_ITCH50.gz` file (2-byte length prefix),
  read in 16 MB chunks; a file that ends inside a message raises.
- `scan(path, symbols)`: learns each symbol's stock locate from the Stock Directory (`R`),
  tracks market hours from System Events (`Q` to `M`), checks the length of every parsed
  message against the specification, and feeds the chosen symbols to `OrderBook`.
- `OrderBook`: orders by reference (side, Price(4) integer price, shares) and displayed size per
  level; adds (`A`, `F`), executions (`E`, and `C` counted only when printable), cancels (`X`),
  deletes (`D`), replaces (`U`), hidden trades (`P`) and crosses (`Q`). Best prices from heaps
  with lazy deletion. It counts problems (orders referenced but missing, sizes below zero) and
  crossed books during market hours.
- Checks: synthetic files built byte by byte from the specification; on a real day, the
  integrity counts and the closing cross against the official close. ADR-0005.
